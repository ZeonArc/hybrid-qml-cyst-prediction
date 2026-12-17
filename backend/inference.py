"""Model loading and single-image inference used by the API."""
from __future__ import annotations

import json
import logging
import threading
import time

import numpy as np
import torch

from . import config
from .config import Settings
from .gradcam_utils import (
    GradCamError,
    compute_gradcam,
    decode_image,
    encode_png_base64,
    overlay_heatmap,
    preprocess_for_model,
    to_data_uri,
)
from .qml_architecture import CheckpointError, HybridCystQNN, count_parameters, load_checkpoint
from .scan_types import DEFAULT_SCAN_TYPE, ScanType, get_scan_type

logger = logging.getLogger(__name__)

SUPPORTED_FORMATS = ["png", "jpeg", "dicom"]


class ModelNotReadyError(RuntimeError):
    """No valid checkpoint is loaded. The API answers 503 instead of guessing."""


class InferenceService:
    def __init__(self, settings: Settings, scan: ScanType | None = None):
        self.settings = settings
        self.scan = scan or get_scan_type(DEFAULT_SCAN_TYPE)
        # The kidney CT model honours the original QML_CHECKPOINT_PATH / QML_EVAL_REPORT settings.
        is_default = self.scan.key == DEFAULT_SCAN_TYPE
        self.checkpoint_path = settings.checkpoint_path if is_default else self.scan.checkpoint_path
        self.eval_report_path = settings.eval_report_path if is_default else self.scan.eval_report_path
        self.model: HybridCystQNN | None = None
        self.meta: dict = {}
        self.error: str | None = "Model not loaded yet."
        self.device: torch.device | None = None
        self.evaluation: dict | None = None
        self.evaluation_note: str | None = None
        self._lock = threading.Lock()  # one inference at a time (shared model, hooks, simulator)

    # ------------------------------------------------------------------ #
    def load(self) -> None:
        """Load the checkpoint. Never falls back to random weights."""
        try:
            self.device = config.resolve_device(self.settings.device)
            self.model, self.meta = load_checkpoint(self.checkpoint_path, self.device,
                                                    expected_class_names=self.scan.class_names)
            self.error = None
            self.evaluation, self.evaluation_note = self._load_evaluation()
            logger.info("[%s] Model loaded on %s (head=%s, qubits=%d, layers=%d, smoke_test=%s)",
                        self.scan.key, self.device, self.model.cfg.head, self.model.cfg.n_qubits, self.model.cfg.n_layers,
                        self.meta.get("is_smoke_test", False))
        except (CheckpointError, RuntimeError) as exc:
            self.model, self.meta = None, {}
            self.error = str(exc)
            logger.info("[%s] Model not ready: %s", self.scan.key, self.error)

    def _load_evaluation(self) -> tuple[dict | None, str | None]:
        """Held-out metrics for the loaded checkpoint, or (None, reason).

        The report is only trusted if its aggregate numbers equal those stored inside the checkpoint at
        training time, so the UI can never show metrics that belong to a different model.
        """
        path = self.eval_report_path
        stored = (self.meta.get("metrics") or {}).get("test")
        if not stored:
            return None, "The checkpoint stores no held-out test metrics."
        if path is None or not path.is_file():
            return None, "No evaluation report found for this checkpoint."
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None, "The evaluation report could not be read."
        if tuple(report.get("class_names", ())) != tuple(self.scan.class_names):
            return None, "The evaluation report uses a different class order."
        for key in ("accuracy", "f1_macro"):
            if report.get(key) is None or stored.get(key) is None or abs(report[key] - stored[key]) > 1e-9:
                return None, "The evaluation report does not match the loaded checkpoint."
        per_class = []
        for folder, name in zip(self.scan.class_names, self.scan.display_names):
            r = report["classification_report"][folder]
            per_class.append({
                "class_name": name, "precision": r["precision"], "recall": r["recall"],
                "f1": r["f1-score"], "support": int(r["support"]),
                "roc_auc": (report.get("roc_auc_per_class") or {}).get(folder),
            })
        return {
            "split": "test",
            "n_samples": report["n_samples"],
            "accuracy": report["accuracy"],
            "f1_macro": report["f1_macro"],
            "roc_auc_ovr_macro": report.get("roc_auc_ovr_macro"),
            "per_class": per_class,
            "confusion_matrix": report["confusion_matrix"],
        }, None

    @property
    def ready(self) -> bool:
        return self.model is not None

    def info(self) -> dict:
        base = {
            "model_ready": self.ready,
            "detail": self.error,
            "device": str(self.device) if self.device else None,
            "classes": list(self.scan.display_names),
            "scan_type": self.scan.public(),
            "image_size": config.IMAGE_SIZE,
            "max_upload_mb": self.settings.max_upload_mb,
            "supported_formats": SUPPORTED_FORMATS,
            "architecture": None, "parameters": None, "checkpoint": None,
            "evaluation": self.evaluation, "evaluation_note": self.evaluation_note,
        }
        if self.model is not None:
            cfg = self.model.cfg
            base["architecture"] = {
                "backbone": "ResNet-18", "head": cfg.head, "n_qubits": cfg.n_qubits, "n_layers": cfg.n_layers,
                "quantum_device": cfg.quantum_device, "use_hadamard": cfg.use_hadamard,
                "bottleneck_hidden": cfg.bottleneck_hidden,
            }
            base["parameters"] = count_parameters(self.model)
            base["checkpoint"] = {
                "provenance": self.meta.get("provenance"),
                "is_smoke_test": bool(self.meta.get("is_smoke_test", False)),
                "created_utc": self.meta.get("created_utc"),
                "best_epoch": (self.meta.get("metrics") or {}).get("best_epoch"),
            }
        return base

    # ------------------------------------------------------------------ #
    def predict(self, raw: bytes, with_gradcam: bool) -> dict:
        """Decode -> preprocess -> hybrid forward (+ Grad-CAM) -> response dict.

        Raises InvalidImageError / UnsupportedFormatError (bad input) or ModelNotReadyError.
        """
        if self.model is None:
            raise ModelNotReadyError(self.error or "Model not ready.")
        t0 = time.perf_counter()
        pre_img, tensor = preprocess_for_model(decode_image(raw))
        x = tensor.unsqueeze(0).to(self.device)
        t_pre = time.perf_counter()

        gradcam_error, cam = None, None
        with self._lock:
            if with_gradcam:
                try:
                    res = compute_gradcam(self.model, x)
                    logits, feats, angles, cam = res.logits, res.features, res.angles, res.cam
                    if res.degenerate:
                        gradcam_error = "Grad-CAM map was empty for this image (no positive class evidence)."
                except GradCamError as exc:
                    logger.warning("Grad-CAM failed: %s", exc)
                    gradcam_error = "Grad-CAM could not be computed for this image."
                    with torch.no_grad():
                        logits, feats, angles = self.model(x)
            else:
                with torch.no_grad():
                    logits, feats, angles = self.model(x)
        t_model = time.perf_counter()

        probs = torch.softmax(logits.float(), dim=1)[0].cpu().numpy()
        idx = int(probs.argmax())
        base_rgb = np.asarray(pre_img)
        gradcam_b64 = None
        if cam is not None:
            try:
                gradcam_b64 = to_data_uri(encode_png_base64(overlay_heatmap(base_rgb, cam)))
            except Exception as exc:  # rendering must never break a valid prediction
                logger.warning("Grad-CAM rendering failed: %s", type(exc).__name__)
                gradcam_error = "Grad-CAM image could not be rendered."
        pre_b64 = to_data_uri(encode_png_base64(base_rgb))
        t_end = time.perf_counter()

        cfg = self.model.cfg
        telemetry = None
        if cfg.head == "quantum":
            telemetry = {
                "num_qubits": cfg.n_qubits,
                "num_layers": cfg.n_layers,
                "encoding_angles_rad": [round(float(a), 4) for a in angles[0].cpu()],
                "pauli_z_expectations": [round(float(z), 4) for z in feats[0].cpu()],
            }
        names = self.scan.display_names
        return {
            "diagnosis": names[idx],
            "class_index": idx,
            "confidence_percent": round(float(probs[idx]) * 100, 2),
            "class_probabilities": {names[i]: round(float(probs[i]) * 100, 2) for i in range(len(names))},
            "quantum_telemetry": telemetry,
            "gradcam_image_base64": gradcam_b64,
            "gradcam_error": gradcam_error,
            "preprocessed_image_base64": pre_b64,
            "inference_latency_ms": round((t_end - t0) * 1000, 2),
            "latency_breakdown_ms": {
                "preprocess_ms": round((t_pre - t0) * 1000, 2),
                "model_ms": round((t_model - t_pre) * 1000, 2),
                "render_ms": round((t_end - t_model) * 1000, 2),
            },
            "is_smoke_test_checkpoint": bool(self.meta.get("is_smoke_test", False)),
        }
