"""Reproducible ablation experiments (spec section 6).

    python -m backend.ablations a --epochs 10 --seeds 42 43 44            # classical vs hybrid head
    python -m backend.ablations b --qubits 2 4 6 8 --layers 1 2 3 4       # circuit width x depth
    python -m backend.ablations c --fractions 0.1 0.25 0.5 1.0 --seeds 42 43 44   # low-data regime

All runs share the same validated dataset, fixed val/test sets, preprocessing, optimiser and
epoch budget; only the factor under study changes. Results go to outputs/ablations/<exp>/ as
results.csv / results.json / summary.csv / *.png. The quantum model is NOT assumed to win:
whatever the numbers show (including negative results) is what gets reported.
Each run directory holds its own history, test evaluation and checkpoint (not copied to
backend/weights). Use --resume to skip runs that already finished.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path
from typing import Sequence

import numpy as np

from . import config
from .config import ModelConfig
from .dataset import validate_dataset
from .train_hybrid import RECIPES, DataLeakageError, TrainConfig, run_training
from .scan_types import DEFAULT_SCAN_TYPE, SCAN_TYPES, get_scan_type

logger = logging.getLogger("ablations")

METRICS = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "roc_auc_ovr_macro"]


# --------------------------------------------------------------------------- #
# Run specification
# --------------------------------------------------------------------------- #
def plan_runs(exp: str, args: argparse.Namespace) -> list[dict]:
    runs = []
    if exp == "a":
        for head, seed in itertools.product(("classical", "quantum"), args.seeds):
            runs.append(dict(head=head, n_qubits=4, n_layers=args.n_layers, fraction=1.0, seed=seed))
    elif exp == "b":
        for n, l, seed in itertools.product(args.qubits, args.layers, args.seeds):
            runs.append(dict(head="quantum", n_qubits=n, n_layers=l, fraction=1.0, seed=seed))
    elif exp == "c":
        for head, frac, seed in itertools.product(("classical", "quantum"), args.fractions, args.seeds):
            runs.append(dict(head=head, n_qubits=4, n_layers=args.n_layers, fraction=frac, seed=seed))
    for r in runs:
        r["name"] = f"{r['head']}_q{r['n_qubits']}_l{r['n_layers']}_f{int(r['fraction'] * 100):03d}_s{r['seed']}"
    return runs


def parameter_table(runs: list[dict]) -> list[dict]:
    """Document how shapes change with the configuration (Experiment B requirement)."""
    seen, rows = set(), []
    for r in runs:
        key = (r["head"], r["n_qubits"], r["n_layers"])
        if key in seen:
            continue
        seen.add(key)
        n, l = r["n_qubits"], r["n_layers"]
        rows.append({
            "head": r["head"], "n_qubits": n, "n_layers": l,
            "bottleneck_output": n, "angle_embedding_inputs": n,
            "circuit_weight_shape": f"({l}, {n}, 3)" if r["head"] == "quantum" else "-",
            "circuit_parameters": l * n * 3 if r["head"] == "quantum" else 0,
            "classifier_shape": f"Linear({n}, {get_scan_type(r.get('scan_type')).num_classes})",
            "statevector_dim": 2 ** n if r["head"] == "quantum" else "-",
        })
    return rows


def flatten(spec: dict, result: dict) -> dict:
    test = result.get("test") or {}
    lat = (result.get("latency_ms") or {})
    row = {k: spec[k] for k in ("name", "head", "n_qubits", "n_layers", "fraction", "seed")}
    row.update({m: test.get(m) for m in METRICS})
    row.update({
        "n_train": result["n_train"], "best_epoch": result["best_epoch"], "epochs_run": result["epochs_run"],
        "best_val_f1": result["best_val"].get("f1_macro"), "train_time_s": result["train_time_s"],
        "latency_forward_median_ms": (lat.get("forward") or {}).get("median_ms"),
        "latency_gradcam_median_ms": (lat.get("forward_plus_gradcam") or {}).get("median_ms"),
        "params_trainable": result["parameters"]["trainable"],
        "params_quantum": result["parameters"]["quantum_circuit"],
    })
    return row


def aggregate(rows: list[dict], keys: Sequence[str]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    out = []
    for key, items in sorted(groups.items()):
        agg = dict(zip(keys, key), n_seeds=len(items))
        for m in METRICS + ["train_time_s", "latency_forward_median_ms", "best_val_f1"]:
            vals = [i[m] for i in items if i.get(m) is not None]
            agg[f"{m}_mean"] = float(np.mean(vals)) if vals else None
            agg[f"{m}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else None
        out.append(agg)
    return out


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_a(summary: list[dict], out: Path) -> None:
    plt = _plt()
    metrics = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    fig, ax = plt.subplots(figsize=(7, 4))
    width = 0.38
    for k, s in enumerate(summary):
        means = [s[f"{m}_mean"] or 0 for m in metrics]
        errs = [s[f"{m}_std"] or 0 for m in metrics]
        ax.bar(np.arange(len(metrics)) + (k - 0.5) * width, means, width, yerr=errs, capsize=3,
               label=f"{s['head']} head (n={s['n_seeds']})")
    ax.set_xticks(range(len(metrics)), metrics)
    ax.set(ylim=(0, 1.05), title="Experiment A: classical vs hybrid head (test set, mean ± std)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "experiment_a.png", dpi=150)
    plt.close(fig)


def plot_b(summary: list[dict], out: Path) -> None:
    plt = _plt()
    qs = sorted({s["n_qubits"] for s in summary})
    ls = sorted({s["n_layers"] for s in summary})
    for metric, fname in (("f1_macro_mean", "experiment_b_f1.png"), ("train_time_s_mean", "experiment_b_time.png")):
        grid = np.full((len(qs), len(ls)), np.nan)
        for s in summary:
            if s[metric] is not None:
                grid[qs.index(s["n_qubits"]), ls.index(s["n_layers"])] = s[metric]
        fig, ax = plt.subplots(figsize=(5, 4))
        im = ax.imshow(grid, cmap="viridis", aspect="auto")
        ax.set(xticks=range(len(ls)), yticks=range(len(qs)), xlabel="layers L", ylabel="qubits N", title=metric)
        ax.set_xticklabels(ls)
        ax.set_yticklabels(qs)
        for i in range(len(qs)):
            for j in range(len(ls)):
                if not np.isnan(grid[i, j]):
                    ax.text(j, i, f"{grid[i, j]:.3g}", ha="center", va="center", color="w")
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(out / fname, dpi=150)
        plt.close(fig)


def plot_c(summary: list[dict], rows_by_run: dict[str, dict], out: Path) -> None:
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric, title in ((axes[0], "f1_macro", "Test macro-F1"), (axes[1], "accuracy", "Test accuracy")):
        for head in ("classical", "quantum"):
            pts = sorted((s for s in summary if s["head"] == head), key=lambda s: s["fraction"])
            if not pts:
                continue
            x = [100 * s["fraction"] for s in pts]
            m = np.array([s[f"{metric}_mean"] or np.nan for s in pts])
            sd = np.array([s[f"{metric}_std"] or 0 for s in pts])
            ax.plot(x, m, marker="o", label=head)
            ax.fill_between(x, m - sd, m + sd, alpha=0.2)
        ax.set(xlabel="% of training data", title=title, xscale="log")
        ax.set_xticks([10, 25, 50, 100], ["10", "25", "50", "100"])
        ax.legend()
    fig.suptitle("Experiment C: low-data regime (mean ± std over seeds)")
    fig.tight_layout()
    fig.savefig(out / "experiment_c_performance_vs_data.png", dpi=150)
    plt.close(fig)

    # per-epoch validation macro-F1 (learning curves), mean over seeds
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, head in zip(axes, ("classical", "quantum")):
        by_frac: dict[float, list[list[float]]] = defaultdict(list)
        for spec in rows_by_run.values():
            if spec["head"] == head and spec.get("history"):
                by_frac[spec["fraction"]].append([h["val_f1_macro"] for h in spec["history"]])
        for frac, curves in sorted(by_frac.items()):
            n = max(len(c) for c in curves)
            padded = np.full((len(curves), n), np.nan)
            for i, c in enumerate(curves):
                padded[i, : len(c)] = c
            ax.plot(range(1, n + 1), np.nanmean(padded, axis=0), label=f"{int(frac * 100)}%")
        ax.set(xlabel="epoch", title=f"{head} head: validation macro-F1")
        ax.legend()
    axes[0].set_ylabel("val macro-F1")
    fig.tight_layout()
    fig.savefig(out / "experiment_c_learning_curves.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- #
def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_experiment(exp: str, args: argparse.Namespace) -> int:
    scan = get_scan_type(args.scan_type)
    args.data_dir = args.data_dir or scan.data_dir
    if args.out_dir is None:
        args.out_dir = config.OUTPUTS_DIR / ("ablations" if scan.key == DEFAULT_SCAN_TYPE else f"{scan.key}/ablations")
    out = Path(args.out_dir) / f"experiment_{exp}"
    out.mkdir(parents=True, exist_ok=True)
    runs = plan_runs(exp, args)
    write_csv(out / "parameter_shapes.csv", parameter_table(runs))
    logger.info("Experiment %s: %d runs -> %s", exp.upper(), len(runs), out)
    if args.dry_run:
        for r in runs:
            print(r["name"])
        return 0

    report, clean = validate_dataset(args.data_dir, class_names=scan.class_names,
                                     check_leakage=not args.skip_leakage_check)
    logger.info("\n%s", report.summary())
    if report.leakage_found and not args.allow_leakage:
        raise DataLeakageError("Cross-split duplicates found; fix the split or pass --allow-leakage.")

    rows, details = [], {}
    for i, spec in enumerate(runs, 1):
        run_dir = out / "runs" / spec["name"]
        summary_file = run_dir / "run_summary.json"
        history_file = run_dir / "history.json"
        if args.resume and summary_file.exists() and history_file.exists():
            result = json.loads(summary_file.read_text(encoding="utf-8"))
            result["history"] = json.loads(history_file.read_text(encoding="utf-8"))
            logger.info("[%d/%d] %s: resumed from disk", i, len(runs), spec["name"])
        else:
            logger.info("[%d/%d] %s", i, len(runs), spec["name"])
            cfg = TrainConfig(
                data_dir=args.data_dir, scan_type=scan.key, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, seed=spec["seed"],
                patience=args.patience, train_fraction=spec["fraction"], num_workers=args.num_workers,
                device=args.device, balanced_loss=args.balanced_loss, out_dir=run_dir, checkpoint_path=run_dir / "model.pth",
                skip_leakage_check=True, allow_leakage=True, smoke_test=args.smoke_test,
                provenance=f"ablation experiment {exp.upper()} / {spec['name']}", deterministic=args.deterministic,
                **{k: v for k, v in RECIPES[args.recipe].items() if k != "balanced_loss"},
                model=ModelConfig(num_classes=scan.num_classes, head=spec["head"], n_qubits=spec["n_qubits"], n_layers=spec["n_layers"],
                                  pretrained=not args.no_pretrained, quantum_device=args.quantum_device,
                                  diff_method=args.diff_method, use_hadamard=not args.no_hadamard),
            )
            result = run_training(cfg, clean_splits=clean)
        rows.append(flatten(spec, result))
        details[spec["name"]] = {**spec, "history": result.get("history", [])}
        write_csv(out / "results.csv", rows)  # incremental: partial results survive a crash

    (out / "results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    keys = {"a": ["head"], "b": ["n_qubits", "n_layers"], "c": ["head", "fraction"]}[exp]
    summary = aggregate(rows, keys)
    write_csv(out / "summary.csv", summary)
    try:
        {"a": lambda: plot_a(summary, out), "b": lambda: plot_b(summary, out),
         "c": lambda: plot_c(summary, details, out)}[exp]()
    except Exception as exc:
        logger.warning("Plotting failed: %s", exc)
    print(json.dumps(summary, indent=2))
    print(f"Results written to {out} (n_seeds per row shown; std is None when only one seed was run)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", choices=["a", "b", "c"])
    ap.add_argument("--scan-type", default=DEFAULT_SCAN_TYPE, choices=list(SCAN_TYPES))
    ap.add_argument("--data-dir", type=Path, default=None, help="default: the scan type's dataset folder")
    ap.add_argument("--out-dir", type=Path, default=None, help="default: outputs/ablations (kidney) or outputs/<scan type>/ablations")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--n-layers", type=int, default=config.N_LAYERS, help="depth for experiments A and C")
    ap.add_argument("--qubits", type=int, nargs="+", default=[2, 4, 6, 8], help="experiment B")
    ap.add_argument("--layers", type=int, nargs="+", default=[1, 2, 3, 4], help="experiment B")
    ap.add_argument("--fractions", type=float, nargs="+", default=[0.1, 0.25, 0.5, 1.0], help="experiment C")
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--balanced-loss", action="store_true", help="inverse-frequency class weights (same for every run)")
    ap.add_argument("--recipe", choices=sorted(RECIPES), default="v1",
                    help="training recipe for every run (v1 = the recipe behind the README results)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--quantum-device", default=ModelConfig().quantum_device)
    ap.add_argument("--diff-method", default=ModelConfig().diff_method)
    ap.add_argument("--no-hadamard", action="store_true")
    ap.add_argument("--no-pretrained", action="store_true", help="random init (offline smoke tests only)")
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--skip-leakage-check", action="store_true")
    ap.add_argument("--allow-leakage", action="store_true")
    ap.add_argument("--smoke-test", action="store_true", help="mark outputs as pipeline smoke tests, not results")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="print the planned runs and exit")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    try:
        return run_experiment(args.experiment, args)
    except (FileNotFoundError, DataLeakageError, RuntimeError) as exc:
        logger.error("%s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
