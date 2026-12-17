"""Held-out evaluation: metrics, confusion matrix, ROC-AUC, predictions and latency.

    python -m backend.evaluate --checkpoint backend/weights/best_hybrid_qnn.pth --split test

Nothing here fabricates numbers: if a metric cannot be computed (for example ROC-AUC when
a class is absent from the split) it is reported as ``null`` together with the reason.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader

from .scan_types import DEFAULT_SCAN_TYPE, SCAN_TYPES, get_scan_type
from . import config
from .dataset import CystDataset, Sample, scan_split
from .gradcam_utils import compute_gradcam
from .qml_architecture import HybridCystQNN, load_checkpoint, time_forward

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Prediction + metrics
# --------------------------------------------------------------------------- #
@torch.no_grad()
def predict_loader(model: HybridCystQNN, loader: DataLoader, device: torch.device):
    """Return (labels, logits) as numpy arrays for every item of ``loader``."""
    model.eval()
    labels, logits = [], []
    for images, y in loader:
        out, _, _ = model(images.to(device))
        logits.append(out.float().cpu().numpy())
        labels.append(np.asarray(y))
    return np.concatenate(labels), np.concatenate(logits)


def softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits.astype(np.float64)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def compute_metrics(
    y_true: np.ndarray, probs: np.ndarray, class_names: Sequence[str] = config.CLASS_NAMES
) -> dict:
    """Accuracy, macro P/R/F1, per-class report, confusion matrix and OvR ROC-AUC."""
    n_cls = len(class_names)
    y_pred = probs.argmax(axis=1)
    labels = list(range(n_cls))
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    metrics: dict = {
        "n_samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(p),
        "recall_macro": float(r),
        "f1_macro": float(f1),
        "classification_report": classification_report(
            y_true, y_pred, labels=labels, target_names=list(class_names), output_dict=True, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "class_names": list(class_names),
        "roc_auc_ovr_macro": None,
        "roc_auc_per_class": None,
        "roc_auc_note": None,
    }
    present = set(np.unique(y_true).tolist())
    if present != set(labels):
        metrics["roc_auc_note"] = f"ROC-AUC unavailable: classes {sorted(set(labels) - present)} absent from this split"
    else:
        try:
            if n_cls == 2:  # scikit-learn's multi-class form rejects two columns; binary AUC is symmetric
                metrics["roc_auc_ovr_macro"] = float(roc_auc_score(y_true, probs[:, 1]))
            else:
                metrics["roc_auc_ovr_macro"] = float(
                    roc_auc_score(y_true, probs, multi_class="ovr", average="macro", labels=labels)
                )
            metrics["roc_auc_per_class"] = {
                class_names[i]: float(roc_auc_score((y_true == i).astype(int), probs[:, i])) for i in labels
            }
        except ValueError as exc:
            metrics["roc_auc_note"] = f"ROC-AUC unavailable: {exc}"
    return metrics


def evaluate_samples(
    model: HybridCystQNN,
    samples: Sequence[Sample],
    device: torch.device,
    batch_size: int = 16,
    num_workers: int = 0,
    class_names: Sequence[str] = config.CLASS_NAMES,
) -> tuple[dict, np.ndarray, np.ndarray]:
    """Evaluate ``model`` on ``samples``. Returns (metrics, y_true, probs)."""
    loader = DataLoader(CystDataset(samples, train=False), batch_size=batch_size, shuffle=False, num_workers=num_workers)
    y_true, logits = predict_loader(model, loader, device)
    probs = softmax_np(logits)
    return compute_metrics(y_true, probs, class_names), y_true, probs


def benchmark_latency(model: HybridCystQNN, device: torch.device, runs: int = 20) -> dict:
    """Latency for batch size 1 on random input (latency is content-independent)."""
    result = {"device": str(device), "forward": time_forward(model, device, runs=runs)}
    x = torch.randn(1, 3, config.IMAGE_SIZE, config.IMAGE_SIZE, device=device)
    times = []
    for i in range(runs + 2):
        t0 = time.perf_counter()
        compute_gradcam(model, x)
        if i >= 2:
            times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    result["forward_plus_gradcam"] = {
        "runs": runs,
        "mean_ms": float(np.mean(times)),
        "median_ms": float(times[len(times) // 2]),
        "p95_ms": float(times[min(len(times) - 1, int(0.95 * len(times)))]),
    }
    return result


# --------------------------------------------------------------------------- #
# Saving
# --------------------------------------------------------------------------- #
def save_confusion_matrix_png(cm: Sequence[Sequence[int]], class_names: Sequence[str], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm_arr = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(cm_arr, cmap="Blues")
    ax.set(xticks=range(len(class_names)), yticks=range(len(class_names)), xlabel="Predicted", ylabel="True",
           title="Confusion matrix")
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            ax.text(j, i, int(cm_arr[i, j]), ha="center", va="center",
                    color="white" if cm_arr[i, j] > cm_arr.max() / 2 else "black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_roc_png(y_true: np.ndarray, probs: np.ndarray, class_names: Sequence[str], path: Path) -> bool:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if set(np.unique(y_true).tolist()) != set(range(len(class_names))):
        return False
    fig, ax = plt.subplots(figsize=(5, 4.5))
    for i, name in enumerate(class_names):
        fpr, tpr, _ = roc_curve((y_true == i).astype(int), probs[:, i])
        ax.plot(fpr, tpr, label=name)
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="One-vs-rest ROC")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def save_evaluation(
    out_dir: Path, metrics: dict, y_true: np.ndarray, probs: np.ndarray,
    samples: Sequence[Sample], extra: dict | None = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    names = metrics["class_names"]
    (out_dir / "metrics.json").write_text(json.dumps({**metrics, **(extra or {})}, indent=2), encoding="utf-8")
    with open(out_dir / "predictions.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["file", "true", "pred", *[f"p_{n}" for n in names]])
        for (path, _), t, p in zip(samples, y_true, probs):
            writer.writerow([path.name, names[int(t)], names[int(p.argmax())], *[f"{v:.6f}" for v in p]])
    save_confusion_matrix_png(metrics["confusion_matrix"], names, out_dir / "confusion_matrix.png")
    save_roc_png(y_true, probs, names, out_dir / "roc_curves.png")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate a trained checkpoint on a dataset split.")
    ap.add_argument("--scan-type", default=DEFAULT_SCAN_TYPE, choices=list(SCAN_TYPES))
    ap.add_argument("--checkpoint", type=Path, default=None, help="default: the scan type's checkpoint")
    ap.add_argument("--data-dir", type=Path, default=None, help="default: the scan type's dataset folder")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, default=None, help="default: outputs/evaluation_<split>")
    ap.add_argument("--latency-runs", type=int, default=20)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    device = config.resolve_device(args.device)
    scan = get_scan_type(args.scan_type)
    checkpoint = args.checkpoint or scan.checkpoint_path
    data_dir = args.data_dir or scan.data_dir
    model, meta = load_checkpoint(checkpoint, device, expected_class_names=scan.class_names)
    samples = scan_split(data_dir, args.split, scan.class_names)
    if not samples:
        logger.error("No images found in %s/%s", data_dir, args.split)
        return 1
    logger.info("Evaluating %d images from split '%s' on %s", len(samples), args.split, device)
    metrics, y_true, probs = evaluate_samples(model, samples, device, args.batch_size, args.num_workers,
                                              class_names=scan.class_names)
    latency = benchmark_latency(model, device, args.latency_runs)
    out_dir = args.out_dir or (config.OUTPUTS_DIR / f"evaluation_{args.split}" if scan.key == DEFAULT_SCAN_TYPE
                               else config.OUTPUTS_DIR / scan.key / f"evaluation_{args.split}")
    save_evaluation(out_dir, metrics, y_true, probs, samples,
                    extra={"latency_ms": latency, "checkpoint_provenance": meta.get("provenance"),
                           "checkpoint_is_smoke_test": meta.get("is_smoke_test", False)})
    print(json.dumps({k: metrics[k] for k in ("n_samples", "accuracy", "precision_macro", "recall_macro",
                                              "f1_macro", "roc_auc_ovr_macro", "roc_auc_note")}, indent=2))
    print("latency (ms):", json.dumps(latency, indent=2))
    print(f"Saved evaluation artefacts to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
