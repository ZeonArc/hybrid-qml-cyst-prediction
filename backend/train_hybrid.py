"""Training pipeline for the hybrid ResNet-18 + VQC model (and its classical baseline).

    python -m backend.train_hybrid --epochs 15 --batch-size 16 --lr 1e-3
    python -m backend.train_hybrid --head classical --checkpoint-path backend/weights/classical.pth
    python -m backend.train_hybrid --recipe v2 ...        # stronger augmentation, cosine LR, label smoothing,
                                                          # balanced sampler, gradient clipping (see RECIPES)

Checkpoint selection and early stopping use the *validation* split only; the *test* split
is evaluated once, after training, with the best weights. For model and recipe choices use
``backend.cross_validate`` (k-fold on train+val), not a single validation split.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import logging
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, WeightedRandomSampler

from . import config
from .config import ModelConfig
from .dataset import (
    CystDataset,
    Sample,
    balanced_sample_weights,
    class_counts,
    class_weights,
    stratified_subset,
    validate_dataset,
)
from .evaluate import benchmark_latency, evaluate_samples, save_evaluation
from .gradcam_utils import AUGMENT_PRESETS
from .qml_architecture import HEADS, HybridCystQNN, count_parameters, save_checkpoint
from .scan_types import DEFAULT_SCAN_TYPE, SCAN_TYPES, get_scan_type

logger = logging.getLogger("train")


class DataLeakageError(RuntimeError):
    """Duplicate images were found across dataset splits."""


# Named recipes. "v1" is the original training recipe (all new options off), so earlier results stay reproducible.
# "v2" targets the over-fitting seen in the README (train accuracy ~99 %, unseen scans much lower) and the rare
# classes of the 8-class ovarian set. Neither is assumed to be better: compare them with backend.cross_validate.
RECIPES: dict[str, dict] = {
    "v1": dict(augment="basic", sampler="shuffle", scheduler="none", warmup_epochs=0, label_smoothing=0.0,
               grad_clip=0.0),
    "v2": dict(augment="strong", sampler="balanced", scheduler="cosine", warmup_epochs=1, label_smoothing=0.1,
               grad_clip=1.0, balanced_loss=False),
}


@dataclass
class TrainConfig:
    data_dir: Path = config.DATASET_DIR
    scan_type: str = DEFAULT_SCAN_TYPE  # decides the class list and order (see backend/scan_types.py)
    epochs: int = 15
    batch_size: int = 16
    lr: float = 1e-3
    backbone_lr_mult: float = 0.1     # layer4 is fine-tuned with lr * mult
    weight_decay: float = 1e-4
    seed: int = 42
    patience: int = 5                 # early stopping on the monitored validation metric
    monitor: str = "f1_macro"         # f1_macro | accuracy | loss
    train_fraction: float = 1.0       # Experiment C
    num_workers: int = 0
    balanced_loss: bool = False
    augment: str = "basic"            # basic | strong (training augmentation preset)
    sampler: str = "shuffle"          # shuffle | balanced (WeightedRandomSampler, every class drawn equally often)
    scheduler: str = "none"           # none | cosine (per-epoch cosine decay after linear warm-up)
    warmup_epochs: int = 0
    label_smoothing: float = 0.0
    grad_clip: float = 0.0            # max gradient norm; 0 = off
    select_on_val: bool = True        # False: no validation split, train exactly `epochs` and keep the last epoch
    device: str = "auto"
    out_dir: Path | None = None
    checkpoint_path: Path = config.DEFAULT_CHECKPOINT
    skip_leakage_check: bool = False
    allow_leakage: bool = False
    eval_test: bool = True
    deterministic: bool = False
    smoke_test: bool = False          # marks the checkpoint as NOT a real result
    provenance: str = "trained with backend/train_hybrid.py"
    model: ModelConfig = field(default_factory=ModelConfig)

    def to_dict(self) -> dict:
        d = {k: (str(v) if isinstance(v, Path) else v) for k, v in self.__dict__.items() if k != "model"}
        d["model"] = self.model.to_dict()
        return d


def set_seed(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False


def _seed_worker(worker_id: int) -> None:
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def _is_better(monitor: str, value: float, best: float) -> bool:
    return value < best if monitor == "loss" else value > best


def make_scheduler(optimizer, kind: str, epochs: int, warmup_epochs: int = 0):
    """Per-epoch LR schedule: linear warm-up for ``warmup_epochs``, then cosine decay to 1 % of the base LR."""
    if kind == "none":
        return None
    if kind != "cosine":
        raise ValueError(f"scheduler must be 'none' or 'cosine', got {kind!r}")
    warmup = max(0, min(warmup_epochs, epochs - 1))

    def factor(epoch: int) -> float:  # epoch = number of completed epochs (0 before the first one)
        if epoch < warmup:
            return (epoch + 1) / (warmup + 1)
        span = max(1, epochs - warmup)
        progress = min(1.0, (epoch - warmup) / span)
        return 0.01 + 0.99 * 0.5 * (1 + np.cos(np.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def check_options(cfg: "TrainConfig") -> None:
    if cfg.augment not in AUGMENT_PRESETS:
        raise ValueError(f"augment must be one of {AUGMENT_PRESETS}")
    if cfg.sampler not in ("shuffle", "balanced"):
        raise ValueError("sampler must be 'shuffle' or 'balanced'")
    if cfg.sampler == "balanced" and cfg.balanced_loss:
        logger.warning("Balanced sampler AND balanced loss both correct for class imbalance; the rare classes "
                       "are then over-weighted twice. Use one of them.")
    if not 0 <= cfg.label_smoothing < 1:
        raise ValueError("label_smoothing must be in [0, 1)")


def run_epoch(model, loader, criterion, device, optimizer=None, num_classes: int = config.NUM_CLASSES,
              grad_clip: float = 0.0):
    """One pass over ``loader``. Trains if ``optimizer`` is given, otherwise evaluates."""
    training = optimizer is not None
    model.train(training)
    total_loss, n = 0.0, 0
    preds, targets = [], []
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits, _, _ = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                if grad_clip > 0:
                    nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], grad_clip)
                optimizer.step()
            total_loss += loss.item() * labels.size(0)
            n += labels.size(0)
            preds.append(logits.argmax(1).cpu().numpy())
            targets.append(labels.cpu().numpy())
    preds, targets = np.concatenate(preds), np.concatenate(targets)
    return {
        "loss": total_loss / max(n, 1),
        "accuracy": float((preds == targets).mean()),
        "f1_macro": float(f1_score(targets, preds, average="macro", labels=list(range(num_classes)), zero_division=0)),
    }


def save_history(history: list[dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    if history:
        with open(out_dir / "history.csv", "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            ep = [h["epoch"] for h in history]
            fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
            axes[0].plot(ep, [h["train_loss"] for h in history], label="train")
            axes[0].plot(ep, [h["val_loss"] for h in history], label="val")
            axes[0].set(xlabel="epoch", ylabel="cross-entropy", title="Loss")
            axes[1].plot(ep, [h["train_accuracy"] for h in history], label="train")
            axes[1].plot(ep, [h["val_accuracy"] for h in history], label="val")
            axes[1].set(xlabel="epoch", ylabel="accuracy", title="Accuracy")
            for ax in axes:
                ax.legend()
            fig.tight_layout()
            fig.savefig(out_dir / "training_curves.png", dpi=150)
            plt.close(fig)
        except Exception as exc:  # plotting must never fail a training run
            logger.warning("Could not save training curves: %s", exc)


def run_training(cfg: TrainConfig, clean_splits: dict[str, list[Sample]] | None = None) -> dict:
    """Train, select the best epoch on validation data, then evaluate on the test split.

    ``clean_splits`` lets callers (ablations) reuse an already validated dataset.
    """
    check_options(cfg)
    set_seed(cfg.seed, cfg.deterministic)
    scan = get_scan_type(cfg.scan_type)
    class_names = scan.class_names
    if cfg.model.num_classes != scan.num_classes:
        raise RuntimeError(f"Model has {cfg.model.num_classes} outputs but scan type '{scan.key}' has "
                           f"{scan.num_classes} classes.")
    device = config.resolve_device(cfg.device)
    out_dir = Path(cfg.out_dir) if cfg.out_dir else config.OUTPUTS_DIR / "training"
    out_dir.mkdir(parents=True, exist_ok=True)

    if clean_splits is None:
        report, clean_splits = validate_dataset(cfg.data_dir, class_names=class_names,
                                                check_leakage=not cfg.skip_leakage_check)
        logger.info("\n%s", report.summary())
        (out_dir / "dataset_report.json").write_text(json.dumps(report.__dict__, indent=2), encoding="utf-8")
        if report.leakage_found and not cfg.allow_leakage:
            raise DataLeakageError(
                "Duplicate / near-duplicate images found across splits (see dataset_report.json). "
                "Re-split with backend/prepare_dataset.py or pass --allow-leakage to override."
            )
    train_all, val_samples, test_samples = clean_splits["train"], clean_splits.get("val", []), clean_splits.get("test", [])
    if not train_all or (cfg.select_on_val and not val_samples):
        raise RuntimeError("Training and validation splits must both contain images.")

    train_samples = stratified_subset(train_all, cfg.train_fraction, cfg.seed) if cfg.train_fraction < 1 else train_all
    if len(train_samples) < 2:
        raise RuntimeError("Need at least 2 training images (BatchNorm requires batches > 1).")
    logger.info("Train %d (%s) | val %d | test %d | device %s | head=%s",
                len(train_samples), class_counts(train_samples, class_names), len(val_samples), len(test_samples), device, cfg.model.head)

    gen = torch.Generator().manual_seed(cfg.seed)
    sampler = None
    if cfg.sampler == "balanced":
        sampler = WeightedRandomSampler(balanced_sample_weights(train_samples, cfg.model.num_classes),
                                        num_samples=len(train_samples), replacement=True, generator=gen)
    train_loader = DataLoader(
        CystDataset(train_samples, train=True, augment=cfg.augment), batch_size=cfg.batch_size,
        shuffle=sampler is None, sampler=sampler,
        drop_last=len(train_samples) > cfg.batch_size, num_workers=cfg.num_workers,
        generator=gen, worker_init_fn=_seed_worker, pin_memory=device.type == "cuda",
        persistent_workers=cfg.num_workers > 0,
    )
    val_loader = DataLoader(CystDataset(val_samples), batch_size=cfg.batch_size, shuffle=False,
                            num_workers=cfg.num_workers, pin_memory=device.type == "cuda",
                            persistent_workers=cfg.num_workers > 0) if val_samples else None

    model = HybridCystQNN(cfg.model).to(device)
    params = count_parameters(model)
    logger.info("Parameters: %s", params)

    backbone_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("backbone.")]
    other_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("backbone.")]
    groups = [{"params": other_params, "lr": cfg.lr}]
    if backbone_params:
        groups.append({"params": backbone_params, "lr": cfg.lr * cfg.backbone_lr_mult})
    optimizer = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)
    scheduler = make_scheduler(optimizer, cfg.scheduler, cfg.epochs, cfg.warmup_epochs)
    weight = class_weights(train_samples, cfg.model.num_classes).to(device) if cfg.balanced_loss else None
    criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=cfg.label_smoothing)
    # Validation loss is always measured without smoothing or class weights so runs stay comparable.
    val_criterion = nn.CrossEntropyLoss()

    best_value = float("inf") if cfg.monitor == "loss" else -float("inf")
    best_state, best_epoch, best_val, stale = None, 0, {}, 0
    history: list[dict] = []
    t_start = time.perf_counter()
    try:
        for epoch in range(1, cfg.epochs + 1):
            t0 = time.perf_counter()
            lr_now = optimizer.param_groups[0]["lr"]
            tr = run_epoch(model, train_loader, criterion, device, optimizer, cfg.model.num_classes, cfg.grad_clip)
            if scheduler is not None:
                scheduler.step()
            nan = float("nan")
            va = (run_epoch(model, val_loader, val_criterion, device, num_classes=cfg.model.num_classes)
                  if val_loader is not None else {"loss": nan, "accuracy": nan, "f1_macro": nan})
            history.append({
                "epoch": epoch, "lr": lr_now, "train_loss": tr["loss"], "train_accuracy": tr["accuracy"],
                "val_loss": va["loss"], "val_accuracy": va["accuracy"], "val_f1_macro": va["f1_macro"],
                "seconds": time.perf_counter() - t0,
            })
            logger.info("Epoch %2d/%d | lr %.2e | train loss %.4f acc %.3f | val loss %.4f acc %.3f f1 %.3f | %.1fs",
                        epoch, cfg.epochs, lr_now, tr["loss"], tr["accuracy"], va["loss"], va["accuracy"],
                        va["f1_macro"], history[-1]["seconds"])
            if not cfg.select_on_val:
                # Refit mode: no validation data; the epoch count was fixed in advance (e.g. from cross-validation).
                best_epoch, best_val = epoch, {}
                best_state = copy.deepcopy(model.state_dict())
                if epoch == cfg.epochs:
                    save_checkpoint(cfg.checkpoint_path, model, metrics={"best_epoch": epoch, "refit": True},
                                    train_config=cfg.to_dict(), class_names=class_names, provenance=cfg.provenance,
                                    is_smoke_test=cfg.smoke_test)
                continue
            if _is_better(cfg.monitor, va[cfg.monitor], best_value):
                best_value, best_epoch, best_val, stale = va[cfg.monitor], epoch, va, 0
                best_state = copy.deepcopy(model.state_dict())
                save_checkpoint(cfg.checkpoint_path, model, metrics={"val": va, "best_epoch": epoch},
                                train_config=cfg.to_dict(), class_names=class_names, provenance=cfg.provenance,
                                is_smoke_test=cfg.smoke_test)
                logger.info("  -> new best (%s=%.4f) -> checkpoint saved", cfg.monitor, best_value)
            else:
                stale += 1
                if stale >= cfg.patience:
                    logger.info("Early stopping: no %s improvement for %d epochs", cfg.monitor, cfg.patience)
                    break
    except KeyboardInterrupt:
        logger.warning("Interrupted; the best checkpoint so far (if any) is kept.")
    train_time = time.perf_counter() - t_start
    save_history(history, out_dir)
    if best_state is None:
        raise RuntimeError("No epoch completed; nothing to save.")

    model.load_state_dict(best_state)
    result: dict = {
        "config": cfg.to_dict(), "parameters": params, "best_epoch": best_epoch, "best_val": best_val,
        "epochs_run": len(history), "train_time_s": train_time, "n_train": len(train_samples),
        "history": history, "test": None, "latency_ms": None, "checkpoint": str(cfg.checkpoint_path),
    }
    if cfg.eval_test and test_samples:
        metrics, y_true, probs = evaluate_samples(model, test_samples, device, cfg.batch_size, cfg.num_workers,
                                                  class_names=class_names)
        result["test"] = metrics
        result["latency_ms"] = benchmark_latency(model, device, runs=10)
        save_evaluation(out_dir / "test_evaluation", metrics, y_true, probs, test_samples,
                        extra={"latency_ms": result["latency_ms"]})
        save_checkpoint(cfg.checkpoint_path, model, metrics={"val": best_val, "best_epoch": best_epoch, "test": {
            k: metrics[k] for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro", "roc_auc_ovr_macro")}},
            train_config=cfg.to_dict(), class_names=class_names, provenance=cfg.provenance,
            is_smoke_test=cfg.smoke_test)
        logger.info("TEST | acc %.4f | macro-F1 %.4f | ROC-AUC %s", metrics["accuracy"], metrics["f1_macro"],
                    metrics["roc_auc_ovr_macro"])
    elif cfg.eval_test:
        logger.warning("No test images found: test metrics are unavailable (not estimated).")
    (out_dir / "run_summary.json").write_text(
        json.dumps({k: v for k, v in result.items() if k != "history"}, indent=2, default=str), encoding="utf-8")
    return result


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Train the hybrid (or classical baseline) cyst classifier.")
    d = TrainConfig()
    ap.add_argument("--scan-type", default=DEFAULT_SCAN_TYPE, choices=list(SCAN_TYPES),
                    help="sets the class list and the default data dir, checkpoint and output dir")
    ap.add_argument("--data-dir", type=Path, default=None, help="default: the scan type's dataset folder")
    ap.add_argument("--epochs", type=int, default=d.epochs)
    ap.add_argument("--batch-size", type=int, default=d.batch_size)
    ap.add_argument("--lr", type=float, default=d.lr)
    ap.add_argument("--backbone-lr-mult", type=float, default=d.backbone_lr_mult)
    ap.add_argument("--weight-decay", type=float, default=d.weight_decay)
    ap.add_argument("--seed", type=int, default=d.seed)
    ap.add_argument("--patience", type=int, default=d.patience)
    ap.add_argument("--monitor", choices=["f1_macro", "accuracy", "loss"], default=d.monitor)
    ap.add_argument("--train-fraction", type=float, default=d.train_fraction)
    ap.add_argument("--num-workers", type=int, default=d.num_workers)
    ap.add_argument("--balanced-loss", action="store_true", help="inverse-frequency class weights")
    ap.add_argument("--recipe", choices=sorted(RECIPES), default=None,
                    help="preset for the options below (v1 = original recipe); explicit flags override it")
    ap.add_argument("--augment", choices=AUGMENT_PRESETS, default=None, help="training augmentation (default basic)")
    ap.add_argument("--sampler", choices=["shuffle", "balanced"], default=None, help="default shuffle")
    ap.add_argument("--scheduler", choices=["none", "cosine"], default=None, help="default none")
    ap.add_argument("--warmup-epochs", type=int, default=None, help="default 0")
    ap.add_argument("--label-smoothing", type=float, default=None, help="default 0")
    ap.add_argument("--grad-clip", type=float, default=None, help="max gradient norm, default 0 (off)")
    ap.add_argument("--device", default=d.device, help="auto | cpu | cuda")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--checkpoint-path", type=Path, default=None, help="default: the scan type's checkpoint")
    ap.add_argument("--skip-leakage-check", action="store_true")
    ap.add_argument("--allow-leakage", action="store_true")
    ap.add_argument("--no-eval-test", dest="eval_test", action="store_false")
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--smoke-test", action="store_true", help="mark checkpoint as a pipeline smoke test (not a result)")
    ap.add_argument("--provenance", default=d.provenance)
    m = ModelConfig()
    ap.add_argument("--head", choices=list(HEADS), default=m.head,
                    help="classical_wide is a reference without the 4-number bottleneck, not the hybrid model")
    ap.add_argument("--n-qubits", type=int, default=m.n_qubits)
    ap.add_argument("--n-layers", type=int, default=m.n_layers)
    ap.add_argument("--bottleneck-hidden", type=int, default=m.bottleneck_hidden, help="0 = single linear layer")
    ap.add_argument("--dropout", type=float, default=m.dropout)
    ap.add_argument("--no-hadamard", dest="use_hadamard", action="store_false")
    ap.add_argument("--no-freeze", dest="freeze_backbone", action="store_false", help="fine-tune the whole backbone")
    ap.add_argument("--no-pretrained", dest="pretrained", action="store_false", help="random init (offline/tests only)")
    ap.add_argument("--quantum-device", default=m.quantum_device)
    ap.add_argument("--diff-method", default=m.diff_method)
    return ap


def config_from_args(args: argparse.Namespace) -> TrainConfig:
    scan = get_scan_type(args.scan_type)
    args.data_dir = args.data_dir or scan.data_dir
    args.checkpoint_path = args.checkpoint_path or scan.checkpoint_path
    args.out_dir = args.out_dir or scan.outputs_dir
    model_cfg = ModelConfig(
        num_classes=scan.num_classes, head=args.head, n_qubits=args.n_qubits, n_layers=args.n_layers, bottleneck_hidden=args.bottleneck_hidden,
        dropout=args.dropout, use_hadamard=args.use_hadamard, freeze_backbone=args.freeze_backbone,
        pretrained=args.pretrained, quantum_device=args.quantum_device, diff_method=args.diff_method,
    )
    keys = ["data_dir", "scan_type", "epochs", "batch_size", "lr", "backbone_lr_mult", "weight_decay", "seed", "patience", "monitor",
            "train_fraction", "num_workers", "balanced_loss", "device", "out_dir", "checkpoint_path",
            "skip_leakage_check", "allow_leakage", "eval_test", "deterministic", "smoke_test", "provenance"]
    values = {k: getattr(args, k) for k in keys}
    values.update(recipe_options(args))
    return TrainConfig(model=model_cfg, **values)


RECIPE_KEYS = ("augment", "sampler", "scheduler", "warmup_epochs", "label_smoothing", "grad_clip")


def recipe_options(args: argparse.Namespace) -> dict:
    """Options from ``--recipe`` (if any), with explicitly given flags taking precedence."""
    out = dict(RECIPES[args.recipe]) if getattr(args, "recipe", None) else {}
    if out.pop("balanced_loss", True) is False and args.balanced_loss:
        logger.warning("--balanced-loss given together with --recipe %s (which uses a balanced sampler)", args.recipe)
    for key in RECIPE_KEYS:
        value = getattr(args, key, None)
        if value is not None:
            out[key] = value
    return out


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = config_from_args(build_parser().parse_args(argv))
    try:
        run_training(cfg)
    except (FileNotFoundError, DataLeakageError, RuntimeError) as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
