"""Hybrid ResNet-18 + variational quantum classifier (VQC).

Pipeline (spec sections 3.1, 3.2, 4):

    image (B,3,224,224)
      -> ResNet-18 backbone (layers 1-3 frozen, layer4 trainable) -> 512-d
      -> bottleneck -> n_qubits features -> tanh * pi            (angles in [-pi, pi])
      -> VQC: [H] -> RY(angle) -> L x (Rot per qubit + ring CNOT) -> <Z_i> in [-1, 1]
      -> Linear(n_qubits, num_classes) -> logits

Encoding note
-------------
With ``use_hadamard=True`` (spec behaviour) every qubit goes |0> -> H -> RY(theta).
Because H|0> = RY(pi/2)|0>, the prepared state is RY(theta + pi/2)|0>, i.e. a Bloch
vector (cos theta, 0, -sin theta) instead of (sin theta, 0, cos theta) without H.
The Hadamard is therefore equivalent to a fixed pi/2 shift of the angle which the
first trainable ``Rot`` layer can absorb; it is kept for specification fidelity and
can be removed with ``use_hadamard=False`` (``--no-hadamard``) to ablate it.
(The spec text claims the state is cos(theta/2)|0> + sin(theta/2)|1>; that is the
state *without* the Hadamard.)

The simulator runs on CPU. ``QuantumBlock`` ignores device moves so
``model.to("cuda")`` moves only the classical part.
"""
from __future__ import annotations

import logging
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pennylane as qml
import torch
import torch.nn as nn
import torchvision.models as tv_models

from .config import CLASS_NAMES, IMAGE_SIZE, ModelConfig

logger = logging.getLogger(__name__)

BACKBONE_FEATURES = 512
# "quantum": the hybrid model. "classical": the same 512->...->n bottleneck with a linear head (Experiment A control).
# "classical_wide": reference only, Linear(512 -> classes) without the bottleneck (shows what the bottleneck costs).
HEADS = ("quantum", "classical", "classical_wide")
CHECKPOINT_FORMAT_VERSION = 1


# --------------------------------------------------------------------------- #
# Quantum circuit
# --------------------------------------------------------------------------- #
def make_device(name: str, n_qubits: int) -> qml.devices.Device:
    """Create the PennyLane device; fall back to default.qubit if lightning is missing."""
    try:
        return qml.device(name, wires=n_qubits)
    except Exception as exc:  # pragma: no cover - depends on the installation
        if name == "default.qubit":
            raise
        logger.warning("Device %r unavailable (%s); falling back to default.qubit", name, exc)
        return qml.device("default.qubit", wires=n_qubits)


def make_qnode(cfg: ModelConfig) -> qml.QNode:
    """Build the VQC QNode for ``cfg`` (one device/QNode per model instance)."""
    n_qubits, n_layers = cfg.n_qubits, cfg.n_layers
    dev = make_device(cfg.quantum_device, n_qubits)

    @qml.qnode(dev, interface="torch", diff_method=cfg.diff_method)
    def circuit(inputs, weights):
        """inputs: (batch, n_qubits) angles in [-pi, pi]; weights: (n_layers, n_qubits, 3)."""
        if cfg.use_hadamard:
            for wire in range(n_qubits):
                qml.Hadamard(wires=wire)
        qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
        # ranges=[1]*L -> Rot(phi, theta, omega) on every wire, then CNOT(i, i+1 mod n):
        # the fixed ring topology of spec sections 3.2 / 4.3.
        qml.StronglyEntanglingLayers(weights, wires=range(n_qubits), ranges=[1] * n_layers)
        return [qml.expval(qml.PauliZ(w)) for w in range(n_qubits)]

    return circuit


class QuantumBlock(nn.Module):
    """``qml.qnn.TorchLayer`` wrapper with a stable (batch, n_qubits) output."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_qubits = cfg.n_qubits
        self.n_layers = cfg.n_layers
        self.qnode = make_qnode(cfg)
        self.layer = qml.qnn.TorchLayer(self.qnode, {"weights": (cfg.n_layers, cfg.n_qubits, 3)})

    def _apply(self, fn, *args, **kwargs):  # noqa: D401
        """Ignore device moves (the simulator is CPU-only); allow dtype changes."""
        if fn(torch.zeros(1)).device.type != "cpu":
            return self
        return super()._apply(fn, *args, **kwargs)

    def forward(self, angles: torch.Tensor) -> torch.Tensor:
        batch = angles.shape[0]
        out = self.layer(angles.to("cpu", torch.float32))
        out = out.reshape(batch, self.n_qubits)  # TorchLayer may squeeze batch=1
        return out.to(device=angles.device, dtype=angles.dtype)


# --------------------------------------------------------------------------- #
# Full model
# --------------------------------------------------------------------------- #
class HybridCystQNN(nn.Module):
    """ResNet-18 -> bottleneck -> (VQC | classical) -> linear classifier.

    ``forward`` returns ``(logits, features, angles)`` where ``features`` are the Pauli-Z
    expectation values for ``head="quantum"`` (or ``angles / pi`` for ``head="classical"``,
    the Experiment-A baseline sharing the identical bottleneck). For the reference head
    ``"classical_wide"`` they are the 512 backbone features and ``angles`` is empty.
    """

    def __init__(self, cfg: ModelConfig | None = None):
        super().__init__()
        self.cfg = cfg or ModelConfig()
        if self.cfg.head not in HEADS:
            raise ValueError(f"head must be one of {HEADS}, got {self.cfg.head!r}")

        weights = tv_models.ResNet18_Weights.DEFAULT if self.cfg.pretrained else None
        self.backbone = tv_models.resnet18(weights=weights)
        if self.cfg.freeze_backbone:
            for name, param in self.backbone.named_parameters():
                if not name.startswith("layer4"):
                    param.requires_grad = False
        self.backbone.fc = nn.Identity()

        n = self.cfg.n_qubits
        if self.cfg.head == "classical_wide":
            # REFERENCE ONLY: no 4-number bottleneck, Linear(512 -> classes) on the ResNet features.
            # It measures how much the narrow bottleneck itself costs; it is not the hybrid model.
            self.bottleneck = nn.Dropout(self.cfg.dropout)
            self.quantum_layer = None
            self.classifier = nn.Linear(BACKBONE_FEATURES, self.cfg.num_classes)
            return
        if self.cfg.bottleneck_hidden > 0:
            self.bottleneck = nn.Sequential(
                nn.Linear(BACKBONE_FEATURES, self.cfg.bottleneck_hidden),
                nn.BatchNorm1d(self.cfg.bottleneck_hidden),
                nn.ReLU(),
                nn.Dropout(self.cfg.dropout),
                nn.Linear(self.cfg.bottleneck_hidden, n),
                nn.Tanh(),
            )
        else:  # spec section 4.1: theta = pi * tanh(W_c f + b_c)
            self.bottleneck = nn.Sequential(nn.Linear(BACKBONE_FEATURES, n), nn.Tanh())

        self.quantum_layer = QuantumBlock(self.cfg) if self.cfg.head == "quantum" else None
        self.classifier = nn.Linear(n, self.cfg.num_classes)

    # Frozen backbone layers must not update BatchNorm running statistics.
    def train(self, mode: bool = True):
        super().train(mode)
        if mode and self.cfg.freeze_backbone:
            for name, module in self.backbone.named_modules():
                if isinstance(module, nn.BatchNorm2d) and not name.startswith("layer4"):
                    module.eval()
        return self

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feats = self.backbone(x)
        if self.cfg.head == "classical_wide":
            return self.classifier(self.bottleneck(feats)), feats, feats.new_zeros(feats.shape[0], 0)
        angles = self.bottleneck(feats) * math.pi  # [-pi, pi]
        if self.quantum_layer is not None:
            features = self.quantum_layer(angles)  # <Z_i> in [-1, 1]
        else:
            features = angles / math.pi
        logits = self.classifier(features)
        return logits, features, angles


def count_parameters(model: HybridCystQNN) -> dict[str, int]:
    """Parameter counts per component (used to state the 36-parameter claim precisely)."""

    def n(module: nn.Module | None, trainable_only: bool = False) -> int:
        if module is None:
            return 0
        return sum(p.numel() for p in module.parameters() if (p.requires_grad or not trainable_only))

    return {
        "backbone_total": n(model.backbone),
        "backbone_trainable": n(model.backbone, True),
        "bottleneck": n(model.bottleneck),
        "quantum_circuit": n(model.quantum_layer),
        "classifier": n(model.classifier),
        "total": n(model),
        "trainable": n(model, True),
    }


# --------------------------------------------------------------------------- #
# Checkpoints
# --------------------------------------------------------------------------- #
def save_checkpoint(
    path: str | Path,
    model: HybridCystQNN,
    *,
    metrics: dict[str, Any] | None = None,
    train_config: dict[str, Any] | None = None,
    class_names: tuple[str, ...] = CLASS_NAMES,
    provenance: str = "trained with backend/train_hybrid.py",
    is_smoke_test: bool = False,
) -> None:
    """Persist weights plus everything needed to rebuild and sanity-check the model.

    Only plain Python types and tensors are stored so the file can be loaded with
    ``torch.load(weights_only=True)``.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "model_config": model.cfg.to_dict(),
        "class_names": list(class_names),
        "image_size": IMAGE_SIZE,
        "preprocessing": {"clahe": True, "imagenet_normalisation": True},
        "metrics": metrics or {},
        "train_config": train_config or {},
        "provenance": provenance,
        "is_smoke_test": bool(is_smoke_test),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versions": {
            "torch": str(torch.__version__),  # TorchVersion is a str subclass; weights_only loading needs plain str
            "pennylane": str(qml.version()),
        },
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


class CheckpointError(RuntimeError):
    """Raised when a checkpoint is missing, unreadable or incompatible."""


def load_checkpoint(
    path: str | Path,
    device: torch.device | str = "cpu",
    expected_class_names: tuple[str, ...] = CLASS_NAMES,
) -> tuple[HybridCystQNN, dict[str, Any]]:
    """Rebuild a model from a checkpoint and validate class mapping and weights."""
    path = Path(path)
    if not path.is_file():
        raise CheckpointError(f"Checkpoint not found: {path.name}. Train a model first (see README).")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise CheckpointError(f"Checkpoint could not be read ({type(exc).__name__}).") from exc
    if not isinstance(payload, dict) or "state_dict" not in payload or "model_config" not in payload:
        raise CheckpointError("Checkpoint has an unexpected format (missing state_dict/model_config).")

    class_names = tuple(payload.get("class_names", ()))
    if class_names != tuple(expected_class_names):
        raise CheckpointError(
            f"Checkpoint class order {class_names} does not match the application order "
            f"{tuple(expected_class_names)}; refusing to load to avoid mislabelled predictions."
        )

    cfg = ModelConfig.from_dict(payload["model_config"])
    cfg.pretrained = False  # weights come from the checkpoint; do not download ImageNet again
    model = HybridCystQNN(cfg)
    try:
        model.load_state_dict(payload["state_dict"], strict=True)
    except RuntimeError as exc:
        raise CheckpointError("Checkpoint weights do not match the model architecture.") from exc
    model.to(device).eval()
    meta = {k: v for k, v in payload.items() if k != "state_dict"}
    return model, meta


def time_forward(model: HybridCystQNN, device: torch.device, runs: int = 20, warmup: int = 3) -> dict[str, float]:
    """Measure forward-pass latency (batch size 1). Latency does not depend on image
    content, so a random tensor is a valid input for timing (never for accuracy)."""
    model.eval()
    x = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
    times: list[float] = []
    with torch.no_grad():
        for i in range(warmup + runs):
            t0 = time.perf_counter()
            model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            if i >= warmup:
                times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    return {
        "runs": runs,
        "mean_ms": sum(times) / len(times),
        "median_ms": times[len(times) // 2],
        "p95_ms": times[min(len(times) - 1, int(0.95 * len(times)))],
    }
