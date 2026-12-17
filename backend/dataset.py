"""Directory-based dataset with a fixed label mapping, integrity checks and leakage detection.

Expected layout (folder names must equal ``config.CLASS_NAMES``)::

    dataset/{train,val,test}/{Normal,Cyst,Tumor}/*.{png,jpg,jpeg,dcm}

The class index comes from ``CLASS_NAMES`` and NOT from alphabetical folder order
(``torchvision.datasets.ImageFolder`` would give Cyst=0, Normal=1, Tumor=2).
"""
from __future__ import annotations

import hashlib
import logging
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .config import CLASS_NAMES, IMAGE_EXTENSIONS
from .gradcam_utils import InvalidImageError, decode_image, preprocess_for_model

logger = logging.getLogger(__name__)

SPLITS = ("train", "val", "test")
Sample = tuple[Path, int]


# --------------------------------------------------------------------------- #
# Scanning
# --------------------------------------------------------------------------- #
def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def scan_split(root: Path, split: str, class_names: Sequence[str] = CLASS_NAMES) -> list[Sample]:
    """All (path, label) pairs of one split. Raises if a class folder is missing."""
    split_dir = Path(root) / split
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Split folder not found: {split_dir}")
    found = {p.name for p in split_dir.iterdir() if p.is_dir()}
    missing = [c for c in class_names if c not in found]
    unexpected = sorted(found - set(class_names))
    if missing:
        raise FileNotFoundError(f"{split_dir}: missing class folder(s) {missing}; expected {list(class_names)}")
    if unexpected:
        logger.warning("%s: ignoring unexpected folder(s) %s", split_dir, unexpected)
    samples: list[Sample] = []
    for label, name in enumerate(class_names):
        samples.extend((p, label) for p in list_images(split_dir / name))
    return samples


def class_counts(samples: Sequence[Sample], class_names: Sequence[str] = CLASS_NAMES) -> dict[str, int]:
    counts = Counter(label for _, label in samples)
    return {name: counts.get(i, 0) for i, name in enumerate(class_names)}


def class_weights(samples: Sequence[Sample], num_classes: int = len(CLASS_NAMES)) -> torch.Tensor:
    """Inverse-frequency weights (mean 1) for an optional balanced loss."""
    counts = np.bincount([label for _, label in samples], minlength=num_classes).astype(np.float64)
    weights = counts.sum() / (num_classes * np.maximum(counts, 1))
    return torch.tensor(weights, dtype=torch.float32)


def balanced_sample_weights(samples: Sequence[Sample], num_classes: int = len(CLASS_NAMES)) -> torch.Tensor:
    """Per-sample weights for ``WeightedRandomSampler`` so every class is drawn equally often on average."""
    labels = np.array([label for _, label in samples])
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    return torch.tensor(1.0 / np.maximum(counts[labels], 1), dtype=torch.double)


def stratified_subset(samples: Sequence[Sample], fraction: float, seed: int) -> list[Sample]:
    """Class-balanced subset. For a fixed seed the subsets are *nested*
    (10 % ⊂ 25 % ⊂ 50 % ⊂ 100 %) so curves differ only by data quantity."""
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    rng = np.random.default_rng(seed)
    by_class: dict[int, list[Sample]] = defaultdict(list)
    for s in samples:
        by_class[s[1]].append(s)
    chosen: list[Sample] = []
    for label in sorted(by_class):
        items = by_class[label]
        order = rng.permutation(len(items))
        k = max(1, int(round(len(items) * fraction)))
        chosen.extend(items[i] for i in order[:k])
    return sorted(chosen, key=lambda s: str(s[0]))


class CystDataset(Dataset):
    """Yields (normalised 3x224x224 tensor, label). CLAHE is applied for every split;
    augmentation only when ``train=True``."""

    def __init__(self, samples: Sequence[Sample], train: bool = False, augment: str = "basic"):
        self.samples = list(samples)
        self.train = train
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[index]
        try:
            _, tensor = preprocess_for_model(decode_image(path.read_bytes()), train=self.train,
                                             augment=self.augment)
        except InvalidImageError as exc:
            raise RuntimeError(f"Unreadable image {path.name}: {exc}") from exc
        return tensor, label


# --------------------------------------------------------------------------- #
# Duplicate / leakage detection
# --------------------------------------------------------------------------- #
DHASH_SIZE = 16                    # 16x16 comparisons -> 256-bit hash
DHASH_BITS = DHASH_SIZE * DHASH_SIZE
# Chosen from the real CT-Kidney data: no cross-class pairs exist up to 9 bits (first at 10), while groups at
# <=8 bits stay small (largest ~2.7 % of images). Larger thresholds chain unrelated slices into huge groups.
NEAR_DUP_THRESHOLD = 8


def dhash(img: Image.Image, hash_size: int = DHASH_SIZE) -> int:
    """(hash_size^2)-bit difference hash, robust to resizing and mild re-compression.

    An 8x8 (64-bit) hash was found to be far too coarse for CT: almost all slices share a similar
    body outline, so thousands of different slices fell within a few bits of each other.
    """
    small = img.convert("L").resize((hash_size + 1, hash_size), Image.BILINEAR)
    px = np.asarray(small, dtype=np.int16)
    bits = (px[:, 1:] > px[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def find_near_duplicate_pairs(
    hashes: Sequence[int], threshold: int, bits: int = DHASH_BITS
) -> Iterator[tuple[int, int, int]]:
    """Yield (i, j, hamming) for all pairs with distance <= threshold.

    Multi-index hashing: split the hash into ``threshold + 1`` chunks. If two hashes differ in at
    most ``threshold`` bits, the differing bits touch at most ``threshold`` chunks, so at least one
    chunk is identical (pigeonhole) and the pair is found in that chunk's bucket. Exact for any threshold.
    """
    n_chunks = threshold + 1
    chunk_bits = -(-bits // n_chunks)  # ceil
    mask = (1 << chunk_bits) - 1
    buckets: list[dict[int, list[int]]] = [defaultdict(list) for _ in range(n_chunks)]
    seen: set[tuple[int, int]] = set()
    for idx, h in enumerate(hashes):
        for c in range(n_chunks):
            key = (h >> (chunk_bits * c)) & mask
            for j in buckets[c][key]:
                if (j, idx) in seen:
                    continue
                seen.add((j, idx))
                dist = bin(hashes[j] ^ h).count("1")
                if dist <= threshold:
                    yield j, idx, dist
            buckets[c][key].append(idx)


@dataclass
class DatasetReport:
    counts: dict[str, dict[str, int]] = field(default_factory=dict)
    corrupted: list[str] = field(default_factory=list)
    exact_duplicates_across_splits: list[tuple[str, str]] = field(default_factory=list)
    near_duplicates_across_splits: list[tuple[str, str, int]] = field(default_factory=list)

    @property
    def leakage_found(self) -> bool:
        return bool(self.exact_duplicates_across_splits or self.near_duplicates_across_splits)

    def summary(self) -> str:
        lines = ["Dataset report:"]
        for split, c in self.counts.items():
            lines.append(f"  {split:5s} {c}  (total {sum(c.values())})")
        lines.append(f"  corrupted/unreadable files : {len(self.corrupted)}")
        lines.append(f"  exact duplicates across splits : {len(self.exact_duplicates_across_splits)}")
        lines.append(f"  near duplicates across splits  : {len(self.near_duplicates_across_splits)}")
        return "\n".join(lines)


def validate_dataset(
    root: Path,
    splits: Sequence[str] = SPLITS,
    class_names: Sequence[str] = CLASS_NAMES,
    check_leakage: bool = True,
    near_threshold: int = NEAR_DUP_THRESHOLD,
) -> tuple[DatasetReport, dict[str, list[Sample]]]:
    """Check class folders, decode every file, and look for duplicates across splits.

    Returns the report and the *clean* samples per split (corrupted files removed).
    Patient-level leakage cannot be checked without patient identifiers; the
    perceptual-hash check catches duplicated / near-identical slices only.
    """
    report = DatasetReport()
    clean: dict[str, list[Sample]] = {}
    hashes: list[int] = []
    origin: list[tuple[str, Path]] = []  # (split, path) per hash
    sha: dict[str, tuple[str, Path]] = {}

    for split in splits:
        samples = scan_split(root, split, class_names)
        report.counts[split] = class_counts(samples, class_names)
        ok: list[Sample] = []
        for path, label in samples:
            try:
                raw = path.read_bytes()
                img = decode_image(raw)
            except (InvalidImageError, OSError):
                report.corrupted.append(str(path))
                continue
            ok.append((path, label))
            if check_leakage:
                digest = hashlib.sha1(raw).hexdigest()
                if digest in sha and sha[digest][0] != split:
                    report.exact_duplicates_across_splits.append((str(sha[digest][1]), str(path)))
                sha.setdefault(digest, (split, path))
                hashes.append(dhash(img))
                origin.append((split, path))
        clean[split] = ok

    if check_leakage:
        for i, j, dist in find_near_duplicate_pairs(hashes, near_threshold):
            if origin[i][0] != origin[j][0]:
                report.near_duplicates_across_splits.append((str(origin[i][1]), str(origin[j][1]), dist))
    return report, clean


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m backend.dataset --data-dir dataset``: validate a prepared dataset."""
    import argparse
    import json

    from . import config

    ap = argparse.ArgumentParser(description="Validate dataset folders, files and cross-split leakage.")
    ap.add_argument("--data-dir", type=Path, default=config.DATASET_DIR)
    ap.add_argument("--skip-leakage-check", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        report, _ = validate_dataset(args.data_dir, check_leakage=not args.skip_leakage_check)
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        return 1
    print(report.summary())
    if report.leakage_found or report.corrupted:
        print(json.dumps(report.__dict__, indent=2)[:4000])
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
