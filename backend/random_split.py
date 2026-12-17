"""CONTROL ONLY: build an ordinary image-level random split that leaks by design.

    python -m backend.random_split --source dataset --dest dataset_random

The project's real split (``backend.prepare_dataset``) keeps every group of near-duplicate slices in one
partition. This script deliberately does the opposite: it takes the same images, ignores the groups and
shuffles individual images into train/val/test, which is what most published work on this dataset does.
Training on the result measures how much slice-level leakage inflates the scores.

* Per-class counts in every partition are identical to the source split, so only the assignment differs.
* Files are hard-linked (no extra disk space); a copy is made if linking fails.
* The manifest keeps each image's near-duplicate group and its partition in the group-aware split, and the
  script reports how many test/val images have a group-mate in the training set.

Never use this split for results that are meant to describe generalisation.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Sequence

from . import config

logger = logging.getLogger("random_split")
SPLITS = ("train", "val", "test")


def leakage_stats(rows: list[dict]) -> dict:
    """How many held-out images share a near-duplicate group with at least one training image."""
    train_groups = {r["group"] for r in rows if r["split"] == "train"}
    splits_of_group: dict[int, set[str]] = defaultdict(set)
    for r in rows:
        splits_of_group[r["group"]].add(r["split"])
    out: dict = {"n_groups": len(splits_of_group),
                 "groups_in_more_than_one_split": sum(len(s) > 1 for s in splits_of_group.values())}
    for split in ("val", "test"):
        held = [r for r in rows if r["split"] == split]
        hit = sum(r["group"] in train_groups for r in held)
        out[split] = {"n": len(held), "with_group_mate_in_train": hit,
                      "fraction": round(hit / len(held), 4) if held else None}
    return out


def build(source: Path, dest: Path, seed: int, mode: str) -> dict:
    manifest = json.loads((source / "split_manifest.json").read_text(encoding="utf-8"))
    files = manifest["files"]
    rng = random.Random(seed)
    rows: list[dict] = []
    for name in config.CLASS_NAMES:
        members = sorted((f for f in files if f["class"] == name), key=lambda f: (f["split"], f["file"]))
        sizes = {s: sum(f["split"] == s for f in members) for s in SPLITS}
        rng.shuffle(members)
        start = 0
        for split in SPLITS:
            for f in members[start:start + sizes[split]]:
                rows.append({"file": f["file"], "class": name, "split": split, "group": f["group"],
                             "group_aware_split": f["split"]})
            start += sizes[split]

    for split in SPLITS:
        for name in config.CLASS_NAMES:
            target = dest / split / name
            target.mkdir(parents=True, exist_ok=True)
            if any(target.iterdir()):
                raise FileExistsError(f"{target} is not empty; delete {dest} first")
    for r in rows:
        src = source / r["group_aware_split"] / r["class"] / r["file"]
        out = dest / r["split"] / r["class"] / r["file"]
        if mode == "hardlink":
            try:
                os.link(src, out)
                continue
            except OSError:
                pass
        shutil.copy2(src, out)

    counts = {s: {n: sum(r["split"] == s and r["class"] == n for r in rows) for n in config.CLASS_NAMES} for s in SPLITS}
    summary = {
        "seed": seed, "n_images": len(rows), "counts": counts, "leakage": leakage_stats(rows),
        "note": "CONTROL ONLY. Image-level random split of the images in the group-aware split; near-duplicate "
                "groups are deliberately ignored, so train and test share near-identical slices.",
    }
    (dest / "split_manifest.json").write_text(json.dumps({"summary": summary, "files": rows}, indent=1), encoding="utf-8")
    (dest / "README.md").write_text(
        "# CONTROL ONLY - leaky random split\n\nBuilt by `python -m backend.random_split`. Train, val and test share "
        "near-duplicate slices on purpose.\nDo not report scores from this folder as model performance.\n", encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build a leaky image-level random split (control experiment only).")
    ap.add_argument("--source", type=Path, default=config.DATASET_DIR, help="group-aware split with split_manifest.json")
    ap.add_argument("--dest", type=Path, default=config.DATASET_DIR.parent / "dataset_random")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mode", choices=["hardlink", "copy"], default="hardlink")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        summary = build(args.source, args.dest, args.seed, args.mode)
    except (FileNotFoundError, FileExistsError) as exc:
        logger.error("%s", exc)
        return 1
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
