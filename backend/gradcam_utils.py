"""Image decoding, CLAHE preprocessing, tensor transforms and Grad-CAM.

The same functions are used by training, evaluation and the API so that the
model always sees identically prepared inputs:

    decode -> resize to 224x224 -> CLAHE (LAB lightness channel) -> [augment: train only]
           -> ToTensor -> ImageNet normalisation

Grad-CAM note: the heat-map highlights image regions that influenced the model's
output for a class. It is NOT evidence that a lesion has been medically localised.
"""
from __future__ import annotations

import base64
import io
import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

from .config import (
    CLAHE_CLIP_LIMIT,
    CLAHE_TILE_GRID,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    MAX_IMAGE_PIXELS,
)

logger = logging.getLogger(__name__)
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS


class InvalidImageError(ValueError):
    """The bytes look like a supported format but cannot be decoded safely."""


class UnsupportedFormatError(InvalidImageError):
    """The bytes are not PNG, JPEG or DICOM (checked by content, not by extension)."""


class GradCamError(RuntimeError):
    """Grad-CAM could not be computed."""


# --------------------------------------------------------------------------- #
# Decoding
# --------------------------------------------------------------------------- #
def sniff_format(raw: bytes) -> str | None:
    """Identify the file type from its magic bytes (never from name or MIME type)."""
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if raw[:3] == b"\xff\xd8\xff":
        return "jpeg"
    if len(raw) > 132 and raw[128:132] == b"DICM":
        return "dicom"
    return None


def _to_uint8(arr: np.ndarray, lo: float | None = None, hi: float | None = None) -> np.ndarray:
    arr = arr.astype(np.float32)
    if lo is None or hi is None:
        lo, hi = np.percentile(arr, [0.5, 99.5])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = float(np.nanmin(arr)), float(np.nanmax(arr))
    if hi <= lo:
        return np.zeros(arr.shape, dtype=np.uint8)
    return np.clip((arr - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)


def _first(value, default: float) -> float:
    """DICOM window values may be a sequence (MultiValue); use the first entry."""
    if value is None:
        return default
    try:
        return float(value[0]) if hasattr(value, "__len__") and not isinstance(value, str) else float(value)
    except (TypeError, ValueError, IndexError):
        return default


def _decode_dicom(raw: bytes) -> Image.Image:
    """DICOM -> displayable 8-bit RGB.

    * applies RescaleSlope/RescaleIntercept (stored values -> HU for CT);
    * windows with WindowCenter/Width if present, a soft-tissue window (40/400) for
      CT without one, and 0.5-99.5 percentile stretch for other modalities;
    * inverts MONOCHROME1; takes the middle frame of multi-frame objects.
    Only pixel data is used: patient identifiers in the header are never read or logged.
    """
    try:
        import pydicom
    except ImportError as exc:  # pragma: no cover
        raise UnsupportedFormatError("DICOM support requires the 'pydicom' package.") from exc
    try:
        ds = pydicom.dcmread(io.BytesIO(raw), force=False)
        rows, cols = int(ds.Rows), int(ds.Columns)
        frames = int(getattr(ds, "NumberOfFrames", 1) or 1)
        if rows * cols > MAX_IMAGE_PIXELS or rows * cols * frames > 4 * MAX_IMAGE_PIXELS:
            raise InvalidImageError("DICOM image dimensions exceed the allowed limit.")
        arr = ds.pixel_array
    except InvalidImageError:
        raise
    except Exception as exc:
        raise InvalidImageError(f"DICOM could not be decoded ({type(exc).__name__}).") from exc

    samples = int(getattr(ds, "SamplesPerPixel", 1))
    if samples == 3:
        if arr.ndim == 4:
            arr = arr[arr.shape[0] // 2]
        return Image.fromarray(_to_uint8(arr, 0, 255 if arr.dtype != np.uint8 else 255)).convert("RGB")

    if arr.ndim == 3:  # multi-frame grayscale -> middle frame
        arr = arr[arr.shape[0] // 2]
    arr = arr.astype(np.float32)
    arr = arr * _first(getattr(ds, "RescaleSlope", None), 1.0) + _first(getattr(ds, "RescaleIntercept", None), 0.0)

    center, width = getattr(ds, "WindowCenter", None), getattr(ds, "WindowWidth", None)
    if center is not None and width is not None:
        c, w = _first(center, 0.0), max(_first(width, 1.0), 1.0)
        gray = _to_uint8(arr, c - w / 2, c + w / 2)
    elif str(getattr(ds, "Modality", "")).upper() == "CT":
        gray = _to_uint8(arr, 40 - 200, 40 + 200)  # soft-tissue window
    else:
        gray = _to_uint8(arr)
    if str(getattr(ds, "PhotometricInterpretation", "")).upper() == "MONOCHROME1":
        gray = 255 - gray
    return Image.fromarray(gray).convert("RGB")


def decode_image(raw: bytes) -> Image.Image:
    """Decode PNG / JPEG / DICOM bytes to an 8-bit RGB PIL image.

    Raises UnsupportedFormatError (wrong type) or InvalidImageError (corrupt/too large).
    """
    if not raw:
        raise InvalidImageError("Empty file.")
    fmt = sniff_format(raw)
    if fmt is None:
        raise UnsupportedFormatError("Unsupported file type. Use PNG, JPEG or DICOM.")
    if fmt == "dicom":
        return _decode_dicom(raw)
    try:
        img = Image.open(io.BytesIO(raw))
        width, height = img.size
        if width * height > MAX_IMAGE_PIXELS:
            raise InvalidImageError("Image dimensions exceed the allowed limit.")
        img.load()  # full decode: surfaces truncated / corrupt data now
        if img.mode in ("I;16", "I;16L", "I;16B", "I", "F"):
            img = Image.fromarray(_to_uint8(np.asarray(img)))
        return img.convert("RGB")
    except InvalidImageError:
        raise
    except Exception as exc:  # PIL raises many types for corrupt data
        raise InvalidImageError(f"Image could not be decoded ({type(exc).__name__}).") from exc


def load_image_path(path: str | Path) -> Image.Image:
    return decode_image(Path(path).read_bytes())


# --------------------------------------------------------------------------- #
# Preprocessing
# --------------------------------------------------------------------------- #
def apply_clahe_rgb(pil_img: Image.Image) -> Image.Image:
    """CLAHE on the L channel of LAB (enhances local contrast, e.g. cyst walls)."""
    img_np = np.asarray(pil_img.convert("RGB"))
    lab = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB)
    l_channel, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID)
    merged = cv2.merge((clahe.apply(l_channel), a, b))
    return Image.fromarray(cv2.cvtColor(merged, cv2.COLOR_LAB2RGB))


def preprocess_image(pil_img: Image.Image, apply_clahe: bool = True) -> Image.Image:
    """Resize to 224x224 then CLAHE. The result is exactly what the network sees
    (before normalisation) and is the image Grad-CAM is overlaid on."""
    img = pil_img.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.BICUBIC)
    return apply_clahe_rgb(img) if apply_clahe else img


_normalise = transforms.Compose(
    [transforms.ToTensor(), transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)]
)
class RandomGamma:
    """Random gamma curve on an 8-bit image (models brightness/gain differences between scanners)."""

    def __init__(self, low: float = 0.8, high: float = 1.25, p: float = 0.5):
        self.low, self.high, self.p = low, high, p

    def __call__(self, img: Image.Image) -> Image.Image:
        if float(torch.rand(1)) >= self.p:
            return img
        gamma = self.low + float(torch.rand(1)) * (self.high - self.low)
        lut = [min(255, int(round(255 * (i / 255) ** gamma))) for i in range(256)] * len(img.getbands())
        return img.point(lut)


class RandomSpeckle:
    """Multiplicative noise, a rough stand-in for ultrasound speckle and CT quantum noise."""

    def __init__(self, sigma: float = 0.08, p: float = 0.3):
        self.sigma, self.p = sigma, p

    def __call__(self, img: Image.Image) -> Image.Image:
        if float(torch.rand(1)) >= self.p:
            return img
        arr = np.asarray(img, dtype=np.float32)
        noise = 1.0 + self.sigma * torch.randn(arr.shape[:2]).numpy()[..., None]
        return Image.fromarray(np.clip(arr * noise, 0, 255).astype(np.uint8))


AUGMENT_PRESETS = ("basic", "strong")


def build_train_augmentation(preset: str = "basic") -> transforms.Compose:
    """Training-only augmentation, applied on the already-preprocessed (resized + CLAHE) PIL image.

    * ``basic``: the original recipe (flip, ±10° rotation, mild brightness/contrast). Kept as the default so
      earlier results stay reproducible.
    * ``strong``: adds scale/position changes, gamma, blur and speckle-like noise. Aimed at the gap between
      training accuracy (~99 %) and validation accuracy seen on unseen scans. Whether it helps must be
      decided on cross-validation scores, never on the test set.
    """
    if preset == "basic":
        return transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
        ])
    if preset == "strong":
        return transforms.Compose([
            transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.75, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomAffine(degrees=15, translate=(0.06, 0.06), scale=(0.95, 1.05)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            RandomGamma(0.8, 1.25, p=0.5),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 1.2))], p=0.2),
            RandomSpeckle(sigma=0.08, p=0.3),
        ])
    raise ValueError(f"augment preset must be one of {AUGMENT_PRESETS}, got {preset!r}")


# Kept for backwards compatibility (the original recipe).
train_augmentation = build_train_augmentation("basic")
_AUGMENTATIONS: dict[str, transforms.Compose] = {"basic": train_augmentation}


def pil_to_tensor(preprocessed: Image.Image) -> torch.Tensor:
    """(3, 224, 224) float tensor, ImageNet-normalised."""
    return _normalise(preprocessed)


def preprocess_for_model(
    pil_img: Image.Image, train: bool = False, augment: str = "basic"
) -> tuple[Image.Image, torch.Tensor]:
    """Full pipeline. Returns (preprocessed PIL image, normalised tensor (3,224,224)).
    ``augment`` selects the training augmentation preset and is ignored when ``train`` is False."""
    pre = preprocess_image(pil_img)
    if not train:
        return pre, pil_to_tensor(pre)
    if augment not in _AUGMENTATIONS:
        _AUGMENTATIONS[augment] = build_train_augmentation(augment)
    return pre, pil_to_tensor(_AUGMENTATIONS[augment](pre))


# --------------------------------------------------------------------------- #
# Encoding helpers
# --------------------------------------------------------------------------- #
def encode_png_base64(rgb: np.ndarray) -> str:
    """Encode an RGB uint8 array as PNG and return the Base64 string (no data-URI prefix)."""
    ok, buffer = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise GradCamError("PNG encoding failed")
    return base64.b64encode(buffer.tobytes()).decode("ascii")


def to_data_uri(b64_png: str) -> str:
    return f"data:image/png;base64,{b64_png}"


# --------------------------------------------------------------------------- #
# Grad-CAM
# --------------------------------------------------------------------------- #
@dataclass
class GradCamResult:
    cam: np.ndarray                 # (H, W) float32 in [0, 1]
    logits: torch.Tensor            # (1, C), detached
    features: torch.Tensor          # (1, n_qubits) <Z> values (or classical features), detached
    angles: torch.Tensor            # (1, n_qubits) encoding angles, detached
    target_class: int
    degenerate: bool                # True if the map was empty/non-finite (returned as zeros)


def compute_gradcam(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_class: int | None = None,
    target_layer: nn.Module | None = None,
    out_size: tuple[int, int] = (IMAGE_SIZE, IMAGE_SIZE),
) -> GradCamResult:
    """Grad-CAM on the final ResNet-18 block in a single forward/backward pass.

    * the forward pass doubles as the prediction pass (no second inference);
    * gradients are taken w.r.t. the captured activation with ``torch.autograd.grad`` so
      no ``.grad`` is accumulated on model parameters;
    * the hook is always removed and the model's train/eval mode is restored;
    * ``target_class=None`` explains the predicted (arg-max) class.
    """
    if input_tensor.ndim != 4 or input_tensor.shape[0] != 1:
        raise GradCamError("Grad-CAM expects a single image tensor of shape (1, 3, H, W)")
    layer = target_layer if target_layer is not None else model.backbone.layer4[-1]
    captured: dict[str, torch.Tensor] = {}
    handle = layer.register_forward_hook(lambda _m, _i, out: captured.__setitem__("act", out))
    was_training = model.training
    model.eval()
    try:
        with torch.enable_grad():  # works even if the caller is inside torch.no_grad()
            x = input_tensor.detach().clone().requires_grad_(True)  # graph exists even if backbone is frozen
            logits, features, angles = model(x)
            cls = int(logits.argmax(dim=1).item()) if target_class is None else int(target_class)
            if not 0 <= cls < logits.shape[1]:
                raise GradCamError(f"target_class {cls} out of range")
            act = captured.get("act")
            if act is None or not act.requires_grad:
                raise GradCamError("Target layer activation was not captured in the autograd graph")
            (grads,) = torch.autograd.grad(logits[0, cls], act)
    except GradCamError:
        raise
    except Exception as exc:
        raise GradCamError(f"Grad-CAM failed ({type(exc).__name__}: {exc})") from exc
    finally:
        handle.remove()
        model.train(was_training)

    act, grads = act.detach()[0], grads.detach()[0]            # (C, h, w)
    weights = grads.mean(dim=(1, 2))                            # (C,)
    cam = torch.relu((weights[:, None, None] * act).sum(dim=0)).cpu().numpy().astype(np.float32)

    degenerate = (not np.isfinite(cam).all()) or float(cam.max()) <= 1e-12
    if degenerate:
        cam = np.zeros(out_size[::-1], dtype=np.float32)
    else:
        cam = cv2.resize(cam, (out_size[1], out_size[0]), interpolation=cv2.INTER_LINEAR)
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return GradCamResult(
        cam=cam.astype(np.float32),
        logits=logits.detach(),
        features=features.detach(),
        angles=angles.detach(),
        target_class=cls,
        degenerate=degenerate,
    )


def overlay_heatmap(base_rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """Blend a JET heat-map of ``cam`` (values in [0,1]) onto ``base_rgb`` (uint8 RGB).
    The map is resized to the base image so overlay and image always align."""
    h, w = base_rgb.shape[:2]
    cam = np.nan_to_num(cam, nan=0.0, posinf=1.0, neginf=0.0)
    if cam.shape != (h, w):
        cam = cv2.resize(cam, (w, h), interpolation=cv2.INTER_LINEAR)
    heat = cv2.applyColorMap(np.uint8(255 * np.clip(cam, 0, 1)), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(base_rgb, 1.0 - alpha, heat, alpha, 0)


def generate_gradcam_base64(
    model: nn.Module,
    input_tensor: torch.Tensor,
    original_pil: Image.Image,
    target_class: int | None = None,
) -> str:
    """Convenience wrapper (spec API): Base64 PNG overlay of Grad-CAM on ``original_pil``."""
    result = compute_gradcam(model, input_tensor, target_class)
    base = np.asarray(original_pil.convert("RGB"))
    return encode_png_base64(overlay_heatmap(base, result.cam))
