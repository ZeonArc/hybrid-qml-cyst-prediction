"""Central configuration for the hybrid classical-quantum cyst classifier.

Everything that must stay identical between training, evaluation and the API
(class order, image size, normalisation, CLAHE parameters, model defaults)
lives here so the three code paths cannot drift apart.
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path) -> None:
    """Tiny .env reader (KEY=VALUE lines). Real environment variables win."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(PROJECT_ROOT / ".env")

# --------------------------------------------------------------------------- #
# Classes. Index order is the single source of truth for labels everywhere.
# --------------------------------------------------------------------------- #
CLASS_NAMES: tuple[str, ...] = ("Normal", "Cyst", "Tumor")  # dataset folder names
CLASS_DISPLAY_NAMES: tuple[str, ...] = (
    "Normal Tissue",
    "Cystic Lesion (Cyst)",
    "Solid Mass / Tumor",
)
NUM_CLASSES = len(CLASS_NAMES)

# --------------------------------------------------------------------------- #
# Preprocessing
# --------------------------------------------------------------------------- #
IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID = (8, 8)
MAX_IMAGE_PIXELS = 50_000_000  # decompression-bomb guard (Pillow / DICOM)

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".dcm")

# --------------------------------------------------------------------------- #
# Model defaults
# --------------------------------------------------------------------------- #
N_QUBITS = 4
N_LAYERS = 3


@dataclass
class ModelConfig:
    """Architecture hyper-parameters. Serialised into every checkpoint."""

    num_classes: int = NUM_CLASSES
    n_qubits: int = N_QUBITS
    n_layers: int = N_LAYERS
    head: str = "quantum"            # "quantum" (VQC), "classical" (Linear on the 4 features) or
                                     # "classical_wide" (reference only: Linear on the 512 ResNet features)
    bottleneck_hidden: int = 64      # 0 -> single Linear(512, n_qubits) as in spec section 4.1
    dropout: float = 0.2
    use_hadamard: bool = True        # spec section 3.2/4.2: H before RY embedding
    freeze_backbone: bool = True     # freeze everything except resnet layer4
    pretrained: bool = True          # ImageNet weights (downloaded by torchvision on first use)
    quantum_device: str = "lightning.qubit"  # falls back to default.qubit if unavailable
    diff_method: str = "best"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "ModelConfig":
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**known)


# --------------------------------------------------------------------------- #
# Paths and service settings (overridable through environment variables)
# --------------------------------------------------------------------------- #
def _env_path(name: str, default: Path) -> Path:
    value = os.getenv(name)
    return Path(value).expanduser().resolve() if value else default


DATASET_DIR = _env_path("QML_DATASET_DIR", PROJECT_ROOT / "dataset")
OUTPUTS_DIR = _env_path("QML_OUTPUTS_DIR", PROJECT_ROOT / "outputs")
WEIGHTS_DIR = PROJECT_ROOT / "backend" / "weights"
DEFAULT_CHECKPOINT = WEIGHTS_DIR / "best_hybrid_qnn.pth"


@dataclass(frozen=True)
class Settings:
    """Runtime settings for the API."""

    checkpoint_path: Path
    max_upload_mb: float
    cors_origins: tuple[str, ...]
    device: str                 # "auto", "cpu" or "cuda"
    gradcam_default: bool
    log_level: str
    eval_report_path: Path | None = None   # metrics.json of the loaded checkpoint (held-out test split)

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb * 1024 * 1024)


DEFAULT_CORS_ORIGINS = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
)


def load_settings() -> Settings:
    origins = os.getenv("QML_CORS_ORIGINS")
    cors = tuple(o.strip() for o in origins.split(",") if o.strip()) if origins else DEFAULT_CORS_ORIGINS
    return Settings(
        checkpoint_path=_env_path("QML_CHECKPOINT_PATH", DEFAULT_CHECKPOINT),
        max_upload_mb=float(os.getenv("QML_MAX_UPLOAD_MB", "10")),
        cors_origins=cors,
        device=os.getenv("QML_DEVICE", "auto").lower(),
        gradcam_default=os.getenv("QML_ENABLE_GRADCAM", "true").lower() in {"1", "true", "yes"},
        log_level=os.getenv("QML_LOG_LEVEL", "INFO").upper(),
        eval_report_path=_env_path("QML_EVAL_REPORT", OUTPUTS_DIR / "training" / "test_evaluation" / "metrics.json"),
    )


def resolve_device(preference: str = "auto"):
    """Return a torch.device. The quantum simulator always runs on CPU; only
    the classical part moves to the GPU."""
    import torch

    if preference == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("QML_DEVICE=cuda requested but CUDA is not available")
    if preference in ("auto", ""):
        preference = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(preference)
