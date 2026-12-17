"""Tests for the training-recipe options, the reference head and cross-validation.

All images are SYNTHETIC fixtures; these tests check plumbing and invariants (no test-set use during CV, groups
never split across folds, refit mode, recipe precedence), never model quality.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pytest
import torch

from backend import config
from backend.dataset import balanced_sample_weights, scan_split
from backend.gradcam_utils import AUGMENT_PRESETS, build_train_augmentation, preprocess_for_model
from backend.qml_architecture import HybridCystQNN, count_parameters
from tests.conftest import fast_cfg, make_synthetic_dataset, synthetic_image


# ------------------------------------------------------------------ augmentation
@pytest.mark.parametrize("preset", AUGMENT_PRESETS)
def test_augmentation_presets_keep_shape_and_change_pixels(preset):
    img = synthetic_image(1, size=224)
    torch.manual_seed(0)
    outs = [preprocess_for_model(img, train=True, augment=preset)[1] for _ in range(4)]
    assert all(o.shape == (3, config.IMAGE_SIZE, config.IMAGE_SIZE) for o in outs)
    assert all(torch.isfinite(o).all() for o in outs)
    assert any(not torch.equal(outs[0], o) for o in outs[1:])


def test_augmentation_is_never_applied_at_evaluation():
    img = synthetic_image(2, size=224)
    a = preprocess_for_model(img, train=False, augment="strong")[1]
    b = preprocess_for_model(img)[1]
    assert torch.equal(a, b)


def test_unknown_augmentation_preset_is_rejected():
    with pytest.raises(ValueError):
        build_train_augmentation("extreme")


# ------------------------------------------------------------------ class balance
def test_balanced_sampler_weights_give_every_class_equal_mass(tmp_path):
    samples = [(tmp_path / f"{i}.png", 0) for i in range(30)] + [(tmp_path / f"b{i}.png", 1) for i in range(6)] + \
              [(tmp_path / f"c{i}.png", 2) for i in range(2)]
    w = balanced_sample_weights(samples, 3).numpy()
    labels = np.array([y for _, y in samples])
    mass = [w[labels == c].sum() for c in range(3)]
    assert np.allclose(mass, mass[0])


# ------------------------------------------------------------------ schedule
def test_cosine_schedule_warms_up_then_decays():
    from backend.train_hybrid import make_scheduler

    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([p], lr=1.0)
    sched = make_scheduler(opt, "cosine", epochs=10, warmup_epochs=2)
    lrs = []
    for _ in range(10):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert lrs[0] < lrs[1] < lrs[2]                     # warm-up
    assert lrs[2] == pytest.approx(1.0)                 # peak = base LR
    assert all(a >= b for a, b in zip(lrs[2:], lrs[3:]))  # monotone decay afterwards
    assert 0.0 < lrs[-1] < 0.2
    assert make_scheduler(opt, "none", 10) is None


def test_recipe_flags_override_the_preset():
    from backend.train_hybrid import build_parser, config_from_args

    args = build_parser().parse_args(["--recipe", "v2", "--augment", "basic", "--no-pretrained"])
    cfg = config_from_args(args)
    assert cfg.augment == "basic"                        # explicit flag wins
    assert cfg.sampler == "balanced" and cfg.scheduler == "cosine" and cfg.label_smoothing == 0.1
    assert cfg.balanced_loss is False
    default = config_from_args(build_parser().parse_args([]))
    assert (default.augment, default.sampler, default.scheduler, default.label_smoothing, default.grad_clip) == \
        ("basic", "shuffle", "none", 0.0, 0.0)          # no flags = the original recipe


# ------------------------------------------------------------------ reference head
def test_wide_reference_head_skips_the_bottleneck():
    model = HybridCystQNN(fast_cfg(head="classical_wide", num_classes=8)).eval()
    logits, feats, angles = model(torch.randn(2, 3, config.IMAGE_SIZE, config.IMAGE_SIZE))
    assert logits.shape == (2, 8) and feats.shape == (2, 512) and angles.shape == (2, 0)
    params = count_parameters(model)
    assert params["quantum_circuit"] == 0 and params["classifier"] == 512 * 8 + 8


# ------------------------------------------------------------------ folds
def test_group_folds_never_split_a_group_and_cover_every_image():
    from backend.cross_validate import make_folds

    groups = np.repeat(np.arange(40), 5)                 # 40 groups of 5 near-duplicates
    labels = groups % 3
    folds = make_folds(labels.tolist(), groups.tolist(), 5, seed=0)
    allidx = np.concatenate(folds)
    assert sorted(allidx.tolist()) == list(range(len(labels)))
    for f in folds:
        others = np.setdiff1d(np.arange(len(labels)), f)
        assert not set(groups[f]) & set(groups[others])
        assert set(labels[f]) == {0, 1, 2}


def test_ungrouped_folds_are_stratified():
    from backend.cross_validate import make_folds

    labels = [0] * 50 + [1] * 10
    folds = make_folds(labels, None, 5, seed=1)
    assert all(np.bincount(np.asarray(labels)[f], minlength=2).tolist() == [10, 2] for f in folds)


def test_groups_are_read_from_the_split_manifest(tmp_path):
    from backend.cross_validate import load_groups

    root = make_synthetic_dataset(tmp_path / "ds", {"train": 2, "val": 1})
    train, val = scan_split(root, "train"), scan_split(root, "val")
    rows = [{"file": p.name, "class": p.parent.name, "split": s, "group": i // 2}
            for s, items in (("train", train), ("val", val)) for i, (p, _) in enumerate(items)]
    (root / "split_manifest.json").write_text(json.dumps({"files": rows[:-1]}))  # last image unlisted
    split_of = {p: "train" for p, _ in train} | {p: "val" for p, _ in val}
    groups = load_groups(root, train + val, split_of)
    assert groups[:-1] == [r["group"] for r in rows[:-1]]
    assert groups[-1] not in groups[:-1]                 # unlisted image -> its own group


# ------------------------------------------------------------------ training: refit mode + v2 options
def test_refit_mode_trains_without_validation_and_keeps_the_last_epoch(tmp_path):
    from backend.train_hybrid import TrainConfig, run_training

    root = make_synthetic_dataset(tmp_path / "ds", {"train": 3, "val": 1, "test": 1}, size=64)
    pool = scan_split(root, "train")
    cfg = TrainConfig(data_dir=root, epochs=2, batch_size=4, out_dir=tmp_path / "out", device="cpu",
                      checkpoint_path=tmp_path / "refit.pth", select_on_val=False, eval_test=False, smoke_test=True,
                      augment="strong", sampler="balanced", scheduler="cosine", warmup_epochs=1, label_smoothing=0.1,
                      grad_clip=1.0, model=fast_cfg(head="classical"))
    result = run_training(cfg, clean_splits={"train": pool, "val": [], "test": []})
    assert result["best_epoch"] == 2 and result["epochs_run"] == 2
    assert (tmp_path / "refit.pth").exists()
    assert all(math.isnan(h["val_f1_macro"]) for h in result["history"])
    assert result["history"][0]["lr"] < result["history"][1]["lr"] or cfg.warmup_epochs == 0


# ------------------------------------------------------------------ cross-validation end to end
def _cv_args(root, out, extra=()):
    from backend.cross_validate import build_parser

    return build_parser().parse_args([
        "--data-dir", str(root), "--out-dir", str(out), "--tag", "t", "--heads", "classical", "quantum",
        "--folds", "2", "--seeds", "1", "--epochs", "1", "--patience", "1", "--batch-size", "4",
        "--device", "cpu", "--no-pretrained", "--quantum-device", "default.qubit", "--diff-method", "backprop",
        "--skip-leakage-check", "--smoke-test", *extra])


def test_cross_validation_never_reads_the_test_split_until_asked(tmp_path, monkeypatch):
    from backend import cross_validate as cv

    root = make_synthetic_dataset(tmp_path / "ds", {"train": 3, "val": 1, "test": 1}, size=64)
    seen_splits = []
    real = cv.validate_dataset

    def spy(*a, **k):
        seen_splits.append(tuple(k.get("splits", ())))
        return real(*a, **k)

    monkeypatch.setattr(cv, "validate_dataset", spy)
    result = cv.run(_cv_args(root, tmp_path / "out"))
    assert seen_splits == [("train", "val")]
    out = tmp_path / "out" / "t"
    assert (out / "cv_summary.csv").exists() and (out / "cv_paired.csv").exists()
    assert {s["head"] for s in result["summary"]} == {"classical", "quantum"}
    assert result["paired"][0]["n_pairs"] == 2
    assert not (tmp_path / "out" / "test_access_log.jsonl").exists()

    # second call: reuse runs, refit, then one logged look at the test split
    result = cv.run(_cv_args(root, tmp_path / "out", ["--resume", "--refit", "--final-test"]))
    assert seen_splits[-1] == ("train", "val", "test")
    assert set(result["test"]) == {"classical", "quantum"}
    assert result["test"]["quantum"]["n_members"] == 2 and "refit_f1_macro" in result["test"]["quantum"]
    log = (tmp_path / "out" / "test_access_log.jsonl").read_text().splitlines()
    assert len(log) == 1 and json.loads(log[0])["tag"] == "t"
