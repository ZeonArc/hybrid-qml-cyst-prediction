"""The random-split control must keep per-class counts and must report the leakage it creates."""
import json

from backend import config
from backend.random_split import build, leakage_stats


def _make_source(root, per_group=6, groups_per_class=5):
    """A fake group-aware split: every group lives in exactly one partition."""
    rows = []
    gid = 0
    for name in config.CLASS_NAMES:
        for g in range(groups_per_class):
            split = ("train", "train", "train", "val", "test")[g]
            folder = root / split / name
            folder.mkdir(parents=True, exist_ok=True)
            for k in range(per_group):
                fname = f"{name}_{g}_{k}.png"
                (folder / fname).write_bytes(f"{name}{g}{k}".encode())
                rows.append({"file": fname, "class": name, "split": split, "group": gid})
            gid += 1
    (root / "split_manifest.json").write_text(json.dumps({"summary": {}, "files": rows}), encoding="utf-8")
    return rows


def test_leakage_stats_is_zero_for_a_group_aware_split(tmp_path):
    rows = _make_source(tmp_path / "src")
    stats = leakage_stats(rows)
    assert stats["groups_in_more_than_one_split"] == 0
    assert stats["test"]["with_group_mate_in_train"] == 0
    assert stats["val"]["with_group_mate_in_train"] == 0


def test_random_split_keeps_counts_and_reports_leakage(tmp_path):
    src, dest = tmp_path / "src", tmp_path / "random"
    rows = _make_source(src)
    summary = build(src, dest, seed=0, mode="hardlink")

    for split in ("train", "val", "test"):
        for name in config.CLASS_NAMES:
            expected = sum(r["split"] == split and r["class"] == name for r in rows)
            assert summary["counts"][split][name] == expected
            assert len(list((dest / split / name).iterdir())) == expected

    # every source image appears exactly once, with its content intact
    out = json.loads((dest / "split_manifest.json").read_text(encoding="utf-8"))["files"]
    assert sorted((r["class"], r["file"]) for r in out) == sorted((r["class"], r["file"]) for r in rows)
    sample = out[0]
    assert (dest / sample["split"] / sample["class"] / sample["file"]).read_bytes() == \
        (src / sample["group_aware_split"] / sample["class"] / sample["file"]).read_bytes()

    # shuffling images individually breaks the groups apart, and the summary says so
    assert summary["leakage"]["groups_in_more_than_one_split"] > 0
    assert summary["leakage"]["test"]["with_group_mate_in_train"] > 0
    assert "CONTROL ONLY" in summary["note"]


def test_random_split_refuses_to_overwrite(tmp_path):
    src, dest = tmp_path / "src", tmp_path / "random"
    _make_source(src)
    build(src, dest, seed=0, mode="copy")
    try:
        build(src, dest, seed=0, mode="copy")
    except FileExistsError:
        return
    raise AssertionError("second build into a non-empty destination should fail")
