"""K-fold cross-validation on train+val, paired head comparison, and a single final test look.

    # 1. choose a recipe / head on cross-validation scores only (the test split is never read here)
    python -m backend.cross_validate --scan-type ovary_us_otu --tag v2 --recipe v2 \
        --heads quantum classical classical_wide --folds 5 --seeds 42 43 --epochs 60 --patience 15

    # 2. once the choice is made, look at the test split ONCE with the pre-declared models
    python -m backend.cross_validate --scan-type ovary_us_otu --tag v2 --recipe v2 --heads quantum classical \
        --folds 5 --seeds 42 43 --epochs 60 --patience 15 --resume --refit --final-test

Why: the README shows that one validation split is a poor guide on these data (kidney CT: validation and test
macro-F1 were negatively correlated across 16 runs; one seed moved test macro-F1 from 0.70 to 0.91). Pooling
train+val and rotating the validation fold gives every image a turn as validation data, so recipe and head choices
rest on far more held-out images, and seed-to-seed noise is averaged instead of picked from.

* Folds are group-aware when ``<data_dir>/split_manifest.json`` lists near-duplicate groups (kidney CT, PCOS):
  ``StratifiedGroupKFold`` keeps every group inside one fold. Otherwise (MMOTU official split) they are
  stratified by class only. Folds depend only on ``--cv-seed``, so every head and seed sees the same folds and the
  head comparison is *paired*.
* Scores: out-of-fold (OOF) macro-F1 over all train+val images, plus mean ± std of per-run best validation
  macro-F1. Paired differences between heads are reported per (fold, seed) with the number of wins.
* ``--final-test`` evaluates, for each head, the average-probability ensemble of all fold models and (with
  ``--refit``) one model retrained on all of train+val for the median best epoch. Both are declared before the test
  is read; neither is chosen on test scores. Every test look is appended to ``test_access_log.jsonl`` and earlier
  looks are printed, so it stays visible how often a test split has been used.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np

from . import config
from .config import ModelConfig
from .dataset import Sample, validate_dataset
from .evaluate import compute_metrics, evaluate_samples, save_evaluation
from .qml_architecture import HEADS, load_checkpoint
from .scan_types import DEFAULT_SCAN_TYPE, SCAN_TYPES, get_scan_type
from .train_hybrid import RECIPE_KEYS, RECIPES, DataLeakageError, TrainConfig, run_training

logger = logging.getLogger("cross_validate")


# --------------------------------------------------------------------------- #
# Folds
# --------------------------------------------------------------------------- #
def load_groups(data_dir: Path, samples: Sequence[Sample], split_of: dict[Path, str]) -> list[int] | None:
    """Near-duplicate group id per sample from ``split_manifest.json``, or None if the manifest has no groups."""
    manifest = Path(data_dir) / "split_manifest.json"
    if not manifest.is_file():
        return None
    rows = json.loads(manifest.read_text(encoding="utf-8")).get("files", [])
    if not rows or "group" not in rows[0]:
        return None
    lookup = {(r["split"], r["class"], r["file"]): r["group"] for r in rows}
    groups, missing = [], 0
    next_id = max((int(g) for g in lookup.values()), default=0) + 1
    for path, _ in samples:
        key = (split_of[path], path.parent.name, path.name)
        if key in lookup:
            groups.append(int(lookup[key]))
        else:  # not in the manifest: its own group (never merged with anything)
            missing += 1
            groups.append(next_id)
            next_id += 1
    if missing:
        logger.warning("%d images are not listed in %s; each is treated as its own group", missing, manifest.name)
    return groups


def make_folds(labels: Sequence[int], groups: Sequence[int] | None, n_folds: int, seed: int) -> list[np.ndarray]:
    """Validation indices of each fold. Group-aware and class-stratified when groups are given."""
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

    y = np.asarray(labels)
    idx = np.zeros(len(y))
    if groups is not None:
        splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        parts = splitter.split(idx, y, np.asarray(groups))
    else:
        parts = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed).split(idx, y)
    folds = [val for _, val in parts]
    if groups is not None:
        g = np.asarray(groups)
        for a in range(len(folds)):
            for b in range(a + 1, len(folds)):
                if set(g[folds[a]]) & set(g[folds[b]]):
                    raise AssertionError("a near-duplicate group was split across folds")
    return folds


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def mean_std(values: Sequence[float]) -> tuple[float | None, float | None]:
    vals = [v for v in values if v is not None and np.isfinite(v)]
    if not vals:
        return None, None
    return float(np.mean(vals)), (float(np.std(vals, ddof=1)) if len(vals) > 1 else None)


def run_name(head: str, fold: int, seed: int) -> str:
    return f"{head}_fold{fold}_s{seed}"


def build_train_config(args, scan, head: str, seed: int, run_dir: Path, **overrides) -> TrainConfig:
    options = {k: v for k, v in RECIPES[args.recipe].items() if k in RECIPE_KEYS}
    values = dict(
        data_dir=args.data_dir, scan_type=scan.key, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        seed=seed, patience=args.patience, num_workers=args.num_workers, device=args.device,
        balanced_loss=args.balanced_loss, out_dir=run_dir, checkpoint_path=run_dir / "model.pth",
        skip_leakage_check=True, allow_leakage=True, eval_test=False, deterministic=args.deterministic,
        smoke_test=args.smoke_test, provenance=f"cross-validation {args.tag} / {run_dir.name}",
        model=ModelConfig(num_classes=scan.num_classes, head=head, n_qubits=args.n_qubits, n_layers=args.n_layers,
                          pretrained=not args.no_pretrained, quantum_device=args.quantum_device,
                          diff_method=args.diff_method),
        **options,
    )
    values.update(overrides)
    return TrainConfig(**values)


def predict_probs(checkpoint: Path, samples: Sequence[Sample], scan, args) -> tuple[dict, np.ndarray, np.ndarray]:
    device = config.resolve_device(args.device)
    model, _ = load_checkpoint(checkpoint, device, expected_class_names=scan.class_names)
    return evaluate_samples(model, samples, device, args.batch_size, args.num_workers, class_names=scan.class_names)


# --------------------------------------------------------------------------- #
# Main procedure
# --------------------------------------------------------------------------- #
def run(args: argparse.Namespace) -> dict:
    scan = get_scan_type(args.scan_type)
    args.data_dir = Path(args.data_dir or scan.data_dir)
    base = Path(args.out_dir) if args.out_dir else (
        config.OUTPUTS_DIR / ("cv" if scan.key == DEFAULT_SCAN_TYPE else f"{scan.key}/cv"))
    out = base / args.tag
    out.mkdir(parents=True, exist_ok=True)

    splits = ("train", "val", "test") if args.final_test else ("train", "val")
    report, clean = validate_dataset(args.data_dir, splits=splits, class_names=scan.class_names,
                                     check_leakage=not args.skip_leakage_check)
    logger.info("\n%s", report.summary())
    if report.leakage_found and not args.allow_leakage:
        raise DataLeakageError("Cross-split duplicates found; fix the split or pass --allow-leakage.")

    pool: list[Sample] = clean["train"] + clean["val"]
    split_of = {p: "train" for p, _ in clean["train"]} | {p: "val" for p, _ in clean["val"]}
    labels = [y for _, y in pool]
    groups = None if args.no_groups else load_groups(args.data_dir, pool, split_of)
    folds = make_folds(labels, groups, args.folds, args.cv_seed)
    fold_info = {
        "n_pool": len(pool), "grouped": groups is not None, "n_groups": len(set(groups)) if groups else None,
        "cv_seed": args.cv_seed,
        "fold_sizes": [int(len(f)) for f in folds],
        "fold_class_counts": [np.bincount(np.asarray(labels)[f], minlength=scan.num_classes).tolist() for f in folds],
    }
    logger.info("Folds: %s", json.dumps(fold_info))
    settings = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    (out / "cv_config.json").write_text(json.dumps({"settings": settings, "recipe": RECIPES[args.recipe],
                                                    "folds": fold_info}, indent=2), encoding="utf-8")

    # ---- cross-validation runs (train+val only) ----
    rows: list[dict] = []
    oof: dict[tuple[str, int], np.ndarray] = {}  # (head, seed) -> (n_pool, n_classes) probabilities
    total = len(args.heads) * len(args.seeds) * len(folds)
    k = 0
    for head in args.heads:
        for seed in args.seeds:
            probs_all = np.full((len(pool), scan.num_classes), np.nan)
            for fi, val_idx in enumerate(folds):
                k += 1
                val_set = set(val_idx.tolist())
                train_s = [pool[i] for i in range(len(pool)) if i not in val_set]
                val_s = [pool[i] for i in val_idx]
                run_dir = out / "runs" / run_name(head, fi, seed)
                probs_file = run_dir / "val_probs.npy"
                summary_file = run_dir / "run_summary.json"
                if args.resume and probs_file.exists() and summary_file.exists() and (run_dir / "model.pth").exists():
                    result = json.loads(summary_file.read_text(encoding="utf-8"))
                    probs = np.load(probs_file)
                    logger.info("[%d/%d] %s: resumed", k, total, run_dir.name)
                else:
                    logger.info("[%d/%d] %s (train %d, val %d)", k, total, run_dir.name, len(train_s), len(val_s))
                    cfg = build_train_config(args, scan, head, seed, run_dir)
                    result = run_training(cfg, clean_splits={"train": train_s, "val": val_s, "test": []})
                    _, _, probs = predict_probs(run_dir / "model.pth", val_s, scan, args)
                    np.save(probs_file, probs)
                probs_all[val_idx] = probs
                best_val = result.get("best_val") or {}
                rows.append({"head": head, "seed": seed, "fold": fi, "n_train": len(train_s), "n_val": len(val_s),
                             "best_epoch": result.get("best_epoch"), "epochs_run": result.get("epochs_run"),
                             "val_f1_macro": best_val.get("f1_macro"), "val_accuracy": best_val.get("accuracy"),
                             "val_loss": best_val.get("loss"), "train_time_s": result.get("train_time_s")})
                write_csv(out / "cv_runs.csv", rows)
            oof[(head, seed)] = probs_all

    # ---- summaries ----
    y_pool = np.asarray(labels)
    summary = []
    for head in args.heads:
        head_rows = [r for r in rows if r["head"] == head]
        f1_mean, f1_std = mean_std([r["val_f1_macro"] for r in head_rows])
        oof_f1 = [compute_metrics(y_pool, oof[(head, s)], scan.class_names)["f1_macro"] for s in args.seeds]
        oof_auc = [compute_metrics(y_pool, oof[(head, s)], scan.class_names)["roc_auc_ovr_macro"] for s in args.seeds]
        seed_avg = np.mean([oof[(head, s)] for s in args.seeds], axis=0)
        oof_f1_mean, oof_f1_std = mean_std(oof_f1)
        auc_mean, _ = mean_std(oof_auc)
        summary.append({
            "head": head, "recipe": args.recipe, "n_runs": len(head_rows),
            "val_f1_macro_mean": f1_mean, "val_f1_macro_std": f1_std,
            "oof_f1_macro_mean_over_seeds": oof_f1_mean, "oof_f1_macro_std_over_seeds": oof_f1_std,
            "oof_roc_auc_macro_mean_over_seeds": auc_mean,
            "oof_f1_macro_seed_averaged_probs": compute_metrics(y_pool, seed_avg, scan.class_names)["f1_macro"],
            "median_best_epoch": float(np.median([r["best_epoch"] for r in head_rows])),
        })
        save_evaluation(out / f"oof_{head}", compute_metrics(y_pool, seed_avg, scan.class_names), y_pool, seed_avg,
                        pool, extra={"note": "OUT-OF-FOLD predictions on train+val (seed-averaged). Not test data."})
    write_csv(out / "cv_summary.csv", summary)

    paired = []
    for a in range(len(args.heads)):
        for b in range(a + 1, len(args.heads)):
            ha, hb = args.heads[a], args.heads[b]
            ra = {(r["fold"], r["seed"]): r["val_f1_macro"] for r in rows if r["head"] == ha}
            rb = {(r["fold"], r["seed"]): r["val_f1_macro"] for r in rows if r["head"] == hb}
            diffs = [ra[key] - rb[key] for key in ra if key in rb and ra[key] is not None and rb[key] is not None]
            d_mean, d_std = mean_std(diffs)
            paired.append({"head_a": ha, "head_b": hb, "n_pairs": len(diffs), "mean_diff_val_f1_a_minus_b": d_mean,
                           "std_diff": d_std,
                           "sem_diff": d_std / np.sqrt(len(diffs)) if d_std is not None else None,
                           "a_wins": sum(d > 0 for d in diffs), "b_wins": sum(d < 0 for d in diffs),
                           "ties": sum(d == 0 for d in diffs)})
    write_csv(out / "cv_paired.csv", paired)
    print(json.dumps({"summary": summary, "paired": paired}, indent=2))
    print("Fold pairs share training data, so the paired standard error is optimistic; treat small gaps as noise.")

    result = {"summary": summary, "paired": paired, "folds": fold_info, "out_dir": str(out)}

    # ---- optional refit on all of train+val ----
    if args.refit:
        for s in summary:
            head = s["head"]
            epochs = max(1, int(round(s["median_best_epoch"])))
            refit_dir = out / f"refit_{head}"
            if args.resume and (refit_dir / "model.pth").exists():
                logger.info("refit %s: resumed", head)
                continue
            logger.info("Refit %s on all %d train+val images for %d epochs (median best epoch)", head, len(pool), epochs)
            cfg = build_train_config(args, scan, head, args.seeds[0], refit_dir, epochs=epochs, select_on_val=False,
                                     provenance=f"refit on train+val after cross-validation {args.tag} "
                                                f"({epochs} epochs = median best epoch over folds)")
            run_training(cfg, clean_splits={"train": pool, "val": [], "test": []})

    # ---- optional single look at the test split ----
    if args.final_test:
        result["test"] = final_test(args, scan, out, clean["test"], folds)
    return result


def final_test(args, scan, out: Path, test: list[Sample], folds) -> dict:
    if not test:
        raise RuntimeError("No test images found.")
    log = Path(args.test_log or (out.parent / "test_access_log.jsonl"))
    earlier = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()] if log.exists() else []
    if earlier:
        logger.warning("This test split has been evaluated %d time(s) before (see %s). Report that number with "
                       "the result; the test set is no longer untouched.", len(earlier), log)
    y_test = None
    results = {}
    for head in args.heads:
        member_probs, members = [], []
        for seed in args.seeds:
            for fi in range(len(folds)):
                ckpt = out / "runs" / run_name(head, fi, seed) / "model.pth"
                if not ckpt.exists():
                    raise FileNotFoundError(f"{ckpt} missing; run cross-validation first")
                m, y_test, p = predict_probs(ckpt, test, scan, args)
                member_probs.append(p)
                members.append({"fold": fi, "seed": seed, "f1_macro": m["f1_macro"], "accuracy": m["accuracy"]})
        ens = np.mean(member_probs, axis=0)
        ens_metrics = compute_metrics(y_test, ens, scan.class_names)
        save_evaluation(out / f"test_{head}_ensemble", ens_metrics, y_test, ens, test,
                        extra={"members": members, "earlier_test_looks": len(earlier)})
        m_mean, m_std = mean_std([m["f1_macro"] for m in members])
        entry = {"ensemble_f1_macro": ens_metrics["f1_macro"], "ensemble_accuracy": ens_metrics["accuracy"],
                 "ensemble_roc_auc_macro": ens_metrics["roc_auc_ovr_macro"], "n_members": len(members),
                 "single_model_f1_mean": m_mean, "single_model_f1_std": m_std}
        refit_ckpt = out / f"refit_{head}" / "model.pth"
        if refit_ckpt.exists():
            rm, _, rp = predict_probs(refit_ckpt, test, scan, args)
            save_evaluation(out / f"test_{head}_refit", rm, y_test, rp, test, extra={"earlier_test_looks": len(earlier)})
            entry.update(refit_f1_macro=rm["f1_macro"], refit_accuracy=rm["accuracy"],
                         refit_roc_auc_macro=rm["roc_auc_ovr_macro"])
        results[head] = entry
    with open(log, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "tag": args.tag,
                             "scan_type": scan.key, "data_dir": str(args.data_dir), "heads": list(args.heads),
                             "recipe": args.recipe, "results": results}) + "\n")
    print(json.dumps({"test": results, "earlier_test_looks": len(earlier)}, indent=2))
    return results


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scan-type", default=DEFAULT_SCAN_TYPE, choices=list(SCAN_TYPES))
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None, help="default: outputs/cv (kidney) or outputs/<scan type>/cv")
    ap.add_argument("--tag", required=True, help="name of this experiment (sub-folder)")
    ap.add_argument("--recipe", choices=sorted(RECIPES), default="v1")
    ap.add_argument("--heads", nargs="+", choices=list(HEADS), default=["quantum", "classical"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--cv-seed", type=int, default=0, help="fold assignment (keep fixed to compare experiments)")
    ap.add_argument("--no-groups", action="store_true", help="ignore near-duplicate groups (not recommended)")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--balanced-loss", action="store_true")
    ap.add_argument("--n-qubits", type=int, default=config.N_QUBITS)
    ap.add_argument("--n-layers", type=int, default=config.N_LAYERS)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--quantum-device", default=ModelConfig().quantum_device)
    ap.add_argument("--diff-method", default=ModelConfig().diff_method)
    ap.add_argument("--no-pretrained", action="store_true", help="random init (offline smoke tests only)")
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--skip-leakage-check", action="store_true")
    ap.add_argument("--allow-leakage", action="store_true")
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--resume", action="store_true", help="reuse finished runs in the same --tag folder")
    ap.add_argument("--refit", action="store_true", help="retrain each head on all train+val (median best epoch)")
    ap.add_argument("--final-test", action="store_true", help="evaluate the declared models on the test split once")
    ap.add_argument("--test-log", type=Path, default=None, help="default: <out-dir>/test_access_log.jsonl")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    if args.folds < 2:
        logger.error("--folds must be at least 2")
        return 1
    try:
        run(args)
    except (FileNotFoundError, DataLeakageError, RuntimeError, ValueError) as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
