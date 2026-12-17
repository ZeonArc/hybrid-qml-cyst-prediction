"""Shared test fixtures.

IMPORTANT: images and checkpoints produced here are SYNTHETIC TEST FIXTURES. They exist only to
exercise code paths (shapes, validation, API behaviour). They are not medical data and no metric
computed from them says anything about diagnostic performance.
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend import config  # noqa: E402
from backend.config import ModelConfig  # noqa: E402
from backend.qml_architecture import HybridCystQNN, save_checkpoint  # noqa: E402


def fast_cfg(**overrides) -> ModelConfig:
    """Small, offline config: no ImageNet download."""
    base = dict(pretrained=False, quantum_device="default.qubit", diff_method="backprop")
    base.update(overrides)
    return ModelConfig(**base)


def synthetic_image(label: int, seed: int = 0, size: int = 96, mode: str = "RGB") -> Image.Image:
    """Label-dependent synthetic pattern (SYNTHETIC; not a medical image)."""
    rng = np.random.default_rng(seed * 10 + label)
    arr = rng.normal(90, 25, (size, size)).clip(0, 255).astype(np.uint8)
    img = Image.fromarray(arr).convert("RGB")
    draw = ImageDraw.Draw(img)
    c = size // 2 + int(rng.integers(-8, 8))
    if label == 1:      # dark smooth disc
        draw.ellipse([c - 18, c - 18, c + 18, c + 18], fill=(30, 30, 30))
    elif label == 2:    # bright irregular blob
        draw.polygon([(c - 20, c), (c, c - 22), (c + 22, c - 4), (c + 8, c + 20)], fill=(220, 220, 220))
    return img.convert(mode) if mode != "RGB" else img


def image_bytes(img: Image.Image, fmt: str = "PNG") -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def make_synthetic_dataset(root: Path, per_class: dict[str, int] | None = None, size: int = 96) -> Path:
    per_class = per_class or {"train": 6, "val": 3, "test": 3}
    counter = 0
    for split, n in per_class.items():
        for label, name in enumerate(config.CLASS_NAMES):
            folder = root / split / name
            folder.mkdir(parents=True, exist_ok=True)
            for i in range(n):
                counter += 1
                synthetic_image(label, seed=counter, size=size).save(folder / f"{name}_{counter:04d}.png")
    return root


@pytest.fixture(scope="session")
def tiny_model() -> HybridCystQNN:
    """Randomly initialised model shared by read-only tests."""
    import torch

    torch.manual_seed(0)
    return HybridCystQNN(fast_cfg()).eval()


@pytest.fixture(scope="session")
def smoke_checkpoint(tmp_path_factory, tiny_model) -> Path:
    path = tmp_path_factory.mktemp("ckpt") / "smoke.pth"
    save_checkpoint(path, tiny_model, provenance="unit-test fixture (random weights)", is_smoke_test=True)
    return path
