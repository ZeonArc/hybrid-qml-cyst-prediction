"""Decoding, CLAHE, shared preprocessing, dataset mapping, leakage checks."""
from __future__ import annotations

import io
import shutil

import numpy as np
import pytest
import torch
from PIL import Image

from backend import config
from backend.dataset import (
    CystDataset,
    class_counts,
    dhash,
    NEAR_DUP_THRESHOLD,
    find_near_duplicate_pairs,
    scan_split,
    stratified_subset,
    validate_dataset,
)
from backend.gradcam_utils import (
    InvalidImageError,
    UnsupportedFormatError,
    apply_clahe_rgb,
    decode_image,
    preprocess_for_model,
    preprocess_image,
    sniff_format,
)
from tests.conftest import image_bytes, make_synthetic_dataset, synthetic_image


# ------------------------------------------------------------------ decoding
def test_sniff_formats():
    img = synthetic_image(1)
    assert sniff_format(image_bytes(img, "PNG")) == "png"
    assert sniff_format(image_bytes(img, "JPEG")) == "jpeg"
    assert sniff_format(b"GIF89a....") is None
    assert sniff_format(b"") is None


@pytest.mark.parametrize("mode", ["RGB", "L", "RGBA", "P", "LA"])
def test_decode_png_modes_to_rgb(mode):
    img = synthetic_image(2, mode="RGB").convert(mode)
    out = decode_image(image_bytes(img, "PNG"))
    assert out.mode == "RGB" and out.size == img.size


def test_decode_jpeg_grayscale():
    out = decode_image(image_bytes(synthetic_image(0).convert("L"), "JPEG"))
    assert out.mode == "RGB"


def test_decode_16bit_png_is_scaled_not_clipped():
    arr = np.linspace(0, 60000, 64 * 64, dtype=np.uint16).reshape(64, 64)
    out = np.asarray(decode_image(image_bytes(Image.fromarray(arr), "PNG")))
    assert out.max() > 200 and out.min() < 20  # full dynamic range preserved


def test_truncated_and_corrupt_images_raise_invalid():
    good = image_bytes(synthetic_image(1), "PNG")
    with pytest.raises(InvalidImageError):
        decode_image(good[: len(good) // 2])
    with pytest.raises(InvalidImageError):
        decode_image(good[:40] + b"\x00" * 200)


def test_non_image_and_empty_are_rejected():
    with pytest.raises(UnsupportedFormatError):
        decode_image(b"<html>not an image</html>")
    with pytest.raises(InvalidImageError):
        decode_image(b"")


def test_extension_is_irrelevant_content_decides():
    # a JPEG decodes regardless of any claimed name; text pretending to be an image does not
    assert decode_image(image_bytes(synthetic_image(0), "JPEG")).mode == "RGB"
    with pytest.raises(UnsupportedFormatError):
        decode_image(b"MZ\x90\x00this is an exe renamed to .png")


def _dicom_bytes(pixels: np.ndarray, photometric="MONOCHROME2", modality="CT", slope=1.0, intercept=-1024.0, window=None):
    pydicom = pytest.importorskip("pydicom")
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
    ds.Modality, ds.PhotometricInterpretation = modality, photometric
    ds.Rows, ds.Columns = pixels.shape
    ds.SamplesPerPixel, ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 1, 16, 16, 15, 0
    ds.RescaleSlope, ds.RescaleIntercept = slope, intercept
    if window:
        ds.WindowCenter, ds.WindowWidth = window
    ds.PixelData = pixels.astype(np.uint16).tobytes()
    buf = io.BytesIO()
    pydicom.dcmwrite(buf, ds, enforce_file_format=True)
    return buf.getvalue()


def test_dicom_ct_rescale_and_window():
    # stored value 1064 -> HU 40 (soft-tissue centre): should land mid-grey with the default CT window
    px = np.full((32, 32), 1064, dtype=np.uint16)
    out = np.asarray(decode_image(_dicom_bytes(px)))
    assert out.shape == (32, 32, 3) and 100 < out.mean() < 156


def test_dicom_monochrome1_is_inverted():
    px = np.tile(np.linspace(0, 4000, 32, dtype=np.uint16), (32, 1))
    a = np.asarray(decode_image(_dicom_bytes(px, "MONOCHROME2", window=(2000, 4000), intercept=0)))
    b = np.asarray(decode_image(_dicom_bytes(px, "MONOCHROME1", window=(2000, 4000), intercept=0)))
    assert np.abs(a.astype(int) + b.astype(int) - 255).max() <= 1


def test_corrupt_dicom_is_invalid():
    pytest.importorskip("pydicom")
    with pytest.raises(InvalidImageError):
        decode_image(b"\x00" * 128 + b"DICM" + b"garbage" * 10)


# ------------------------------------------------------------------ preprocessing
def test_clahe_preserves_shape_and_increases_contrast():
    rng = np.random.default_rng(0)
    low = (120 + rng.normal(0, 3, (224, 224, 3))).clip(0, 255).astype(np.uint8)
    out = np.asarray(apply_clahe_rgb(Image.fromarray(low)))
    assert out.shape == low.shape and out.dtype == np.uint8
    assert out.std() > low.std()


def test_preprocess_pipeline_shape_range_and_determinism():
    img = synthetic_image(1, size=300)
    pre, t1 = preprocess_for_model(img)
    _, t2 = preprocess_for_model(img)
    assert pre.size == (224, 224) and t1.shape == (3, 224, 224) and t1.dtype == torch.float32
    assert torch.equal(t1, t2)                        # eval preprocessing is deterministic
    assert -2.2 < t1.min() and t1.max() < 2.7          # ImageNet-normalised range


def test_train_augmentation_changes_pixels_but_keeps_shape():
    img = synthetic_image(2, size=224)
    torch.manual_seed(0)
    outs = [preprocess_for_model(img, train=True)[1] for _ in range(4)]
    assert all(o.shape == (3, 224, 224) for o in outs)
    assert any(not torch.equal(outs[0], o) for o in outs[1:])


def test_training_and_inference_use_the_same_clahe_resized_base():
    img = synthetic_image(1, size=150)
    assert np.array_equal(np.asarray(preprocess_image(img)), np.asarray(preprocess_for_model(img)[0]))


# ------------------------------------------------------------------ dataset
def test_label_mapping_is_canonical_not_alphabetical(tmp_path):
    root = make_synthetic_dataset(tmp_path / "ds", {"train": 2, "val": 1, "test": 1})
    samples = scan_split(root, "train")
    by_label = {}
    for path, label in samples:
        by_label.setdefault(label, set()).add(path.parent.name)
    assert by_label == {0: {"Normal"}, 1: {"Cyst"}, 2: {"Tumor"}}  # ImageFolder would give Cyst=0


def test_missing_class_folder_is_reported(tmp_path):
    root = make_synthetic_dataset(tmp_path / "ds", {"train": 2, "val": 1, "test": 1})
    shutil.rmtree(root / "val" / "Tumor")
    with pytest.raises(FileNotFoundError, match="Tumor"):
        scan_split(root, "val")


def test_dataset_item_shape(tmp_path):
    root = make_synthetic_dataset(tmp_path / "ds", {"train": 1, "val": 1, "test": 1})
    x, y = CystDataset(scan_split(root, "train"))[2]
    assert x.shape == (3, 224, 224) and y == 2


def test_validate_dataset_flags_corrupt_and_cross_split_duplicates(tmp_path):
    root = make_synthetic_dataset(tmp_path / "ds", {"train": 3, "val": 2, "test": 2})
    (root / "train" / "Cyst" / "broken.png").write_bytes(b"\x89PNG\r\n\x1a\nbroken")
    src = next((root / "train" / "Normal").glob("*.png"))
    shutil.copy(src, root / "val" / "Normal" / "copy_of_train.png")                 # exact duplicate
    Image.open(src).save(root / "test" / "Normal" / "recompressed.jpg", quality=90)   # near duplicate
    report, clean = validate_dataset(root)
    assert any("broken.png" in c for c in report.corrupted)
    assert all("broken.png" not in str(p) for p, _ in clean["train"])
    assert report.exact_duplicates_across_splits
    assert report.near_duplicates_across_splits
    assert report.leakage_found


def test_clean_synthetic_dataset_has_no_leakage(tmp_path):
    root = make_synthetic_dataset(tmp_path / "ds", {"train": 4, "val": 2, "test": 2})
    report, _ = validate_dataset(root)
    assert not report.leakage_found and not report.corrupted
    assert report.counts["train"] == {"Normal": 4, "Cyst": 4, "Tumor": 4}


def test_near_duplicate_pairs_use_hamming_threshold():
    a = 0b1010101010101010
    hashes = [a, a ^ 0b1, a ^ 0b111, a ^ (0b1111 << 20), 0x123456789ABCDEF0]
    pairs = {(i, j): d for i, j, d in find_near_duplicate_pairs(hashes, 3)}
    assert pairs[(0, 1)] == 1 and pairs[(0, 2)] == 3 and (0, 3) not in pairs and (0, 4) not in pairs


def test_dhash_stable_under_light_recompression():
    """Light JPEG re-compression (q>=85) stays within the duplicate threshold. Heavy re-compression
    (q~70 moves a 256-bit hash by ~12 bits on these small images) is deliberately NOT treated as a duplicate."""
    img = synthetic_image(1, size=128)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    jpg = Image.open(io.BytesIO(buf.getvalue()))
    assert bin(dhash(img) ^ dhash(jpg)).count("1") <= NEAR_DUP_THRESHOLD


def test_stratified_subsets_are_nested_balanced_and_reproducible(tmp_path):
    root = make_synthetic_dataset(tmp_path / "ds", {"train": 20, "val": 1, "test": 1})
    samples = scan_split(root, "train")
    s10, s25, s50 = (stratified_subset(samples, f, seed=7) for f in (0.1, 0.25, 0.5))
    assert class_counts(s10) == {"Normal": 2, "Cyst": 2, "Tumor": 2}
    assert class_counts(s50) == {"Normal": 10, "Cyst": 10, "Tumor": 10}
    assert set(s10) <= set(s25) <= set(s50)
    assert stratified_subset(samples, 0.25, seed=7) == s25
    assert stratified_subset(samples, 0.25, seed=8) != s25
    with pytest.raises(ValueError):
        stratified_subset(samples, 0.0, seed=1)
