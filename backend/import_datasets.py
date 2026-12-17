"""Convert a raw public download into class folders that ``backend.prepare_dataset`` can split.

    python -m backend.import_datasets ovary_us_otu  --source raw/ovary_mmotu  --dest raw/ovary_us_otu_classes
    python -m backend.import_datasets ovary_us_pcos --source raw/ovary_pcos   --dest raw/ovary_us_pcos_classes
    python -m backend.prepare_dataset --scan-type ovary_us_pcos --source raw/ovary_us_pcos_classes

The importer only re-labels and links files; it never edits images. Any train/test split that came with the
download is deliberately discarded: ``prepare_dataset`` re-splits by near-duplicate groups, which also removes the
cross-split duplicates reported for the Kaggle PCOS set.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Sequence

from .config import IMAGE_EXTENSIONS
from .scan_types import SCAN_TYPES, get_scan_type

logger = logging.getLogger("import_datasets")


def _link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        raise FileExistsError(f"{dst} already exists; use an empty destination")
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _images(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


# --------------------------------------------------------------------------- #
def import_mmotu(source: Path, dest: Path) -> Counter:
    """MMOTU OTU_2d: images plus ``*_cls.txt`` files with lines ``<image name> <label 0-7>``."""
    scan = get_scan_type("ovary_us_otu")
    label_files = sorted(source.rglob("*cls*.txt"))
    if not label_files:
        raise FileNotFoundError(f"No *_cls.txt label files under {source}. Point --source at the unzipped OTU_2d folder.")
    by_stem = {}
    for p in _images(source):
        if "annotation" in p.parts or "label" in p.parent.name.lower() or p.stem.endswith("_binary"):
            continue  # segmentation masks are not inputs
        by_stem.setdefault(p.stem, p)
    counts: Counter = Counter()
    seen: set[str] = set()
    for lf in label_files:
        for line in lf.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = re.split(r"[\s,]+", line.strip())
            if len(parts) < 2 or not parts[-1].isdigit():
                continue
            stem, label = Path(parts[0]).stem, int(parts[-1])
            if stem in seen:
                continue
            if not 0 <= label < scan.num_classes:
                raise ValueError(f"{lf.name}: label {label} outside 0..{scan.num_classes - 1}")
            img = by_stem.get(stem)
            if img is None:
                logger.warning("No image for %s listed in %s", stem, lf.name)
                continue
            seen.add(stem)
            name = scan.class_names[label]
            _link(img, dest / name / img.name)
            counts[name] += 1
    return counts


def split_mmotu_official(source: Path, dest: Path, val_fraction: float = 0.15, seed: int = 42) -> dict:
    """Build ``dest/{train,val,test}/<class>`` from the MMOTU authors' own split.

    Why not ``prepare_dataset``? Its 256-bit dHash cannot tell OTU_2d frames apart: images of *different*
    classes share identical hashes (the dark ultrasound fan dominates the fingerprint), so near-duplicate
    grouping merges most of the set into one mixed-label group. The released split is used instead:
    ``val_cls.txt`` (469 images) becomes our test set, and ``train_cls.txt`` (1,000 images) is divided into
    train and validation, stratified by class. Patient-level separation of the released split is not documented.
    """
    import random

    scan = get_scan_type("ovary_us_otu")
    by_stem = {p.stem: p for p in _images(source / "images")} if (source / "images").is_dir() else {
        p.stem: p for p in _images(source) if "annotation" not in str(p).lower()}

    def read(name: str) -> list[tuple[Path, int]]:
        rows = []
        for line in (source / name).read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[-1].isdigit() and Path(parts[0]).stem in by_stem:
                rows.append((by_stem[Path(parts[0]).stem], int(parts[-1])))
        return rows

    train_rows, test_rows = read("train_cls.txt"), read("val_cls.txt")
    if not train_rows or not test_rows:
        raise FileNotFoundError(f"train_cls.txt / val_cls.txt with matching images not found under {source}")
    overlap = {p.stem for p, _ in train_rows} & {p.stem for p, _ in test_rows}
    if overlap:
        raise ValueError(f"{len(overlap)} images appear in both official splits")
    rng = random.Random(seed)
    by_class: dict[int, list[Path]] = {}
    for p, y in train_rows:
        by_class.setdefault(y, []).append(p)
    assignment = [(p, y, "test") for p, y in test_rows]
    for y, paths in sorted(by_class.items()):
        paths = sorted(paths)
        rng.shuffle(paths)
        n_val = max(1, round(len(paths) * val_fraction))
        assignment += [(p, y, "val") for p in paths[:n_val]] + [(p, y, "train") for p in paths[n_val:]]
    counts: dict[str, Counter] = {s: Counter() for s in ("train", "val", "test")}
    rows = []
    for p, y, split in assignment:
        name = scan.class_names[y]
        _link(p, dest / split / name / p.name)
        counts[split][name] += 1
        rows.append({"file": p.name, "class": name, "split": split})
    for split in counts:
        for name in scan.class_names:
            (dest / split / name).mkdir(parents=True, exist_ok=True)
    summary = {"method": "official MMOTU split (val_cls.txt -> test; train_cls.txt -> stratified train/val)",
               "seed": seed, "val_fraction": val_fraction, "class_names": list(scan.class_names),
               "counts": {s: dict(c) for s, c in counts.items()},
               "note": "Near-duplicate grouping by dHash is not meaningful for these ultrasound frames; "
                       "patient-level separation of the official split is not documented."}
    (dest / "split_manifest.json").write_text(json.dumps({"summary": summary, "files": rows}, indent=1), encoding="utf-8")
    return summary


def import_pcos(source: Path, dest: Path) -> Counter:
    """Kaggle PCOS: folders named ``infected`` (PCOS) and ``notinfected`` (normal), possibly inside train/test."""
    mapping = {"infected": "PCOS", "notinfected": "Normal", "not_infected": "Normal", "normal": "Normal", "pcos": "PCOS"}
    counts: Counter = Counter()
    for img in _images(source):
        cls = next((mapping[p.lower()] for p in reversed(img.parent.parts) if p.lower() in mapping), None)
        if cls is None:
            logger.warning("Skipping %s (no class folder in its path)", img)
            continue
        # keep the original sub-folder in the name so train/test copies with equal names do not collide
        tag = "_".join(p for p in img.parent.relative_to(source).parts)[:60]
        _link(img, dest / cls / f"{tag}__{img.name}")
        counts[cls] += 1
    return counts


IMPORTERS = {"ovary_us_otu": import_mmotu, "ovary_us_pcos": import_pcos}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Turn a raw dataset download into class folders.")
    ap.add_argument("scan_type", choices=sorted(IMPORTERS))
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--dest", type=Path, required=True)
    ap.add_argument("--official-split", action="store_true",
                    help="ovary_us_otu only: write train/val/test directly from the released split")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.dest.exists() and any(args.dest.iterdir()):
        logger.error("%s is not empty", args.dest)
        return 1
    if args.official_split:
        if args.scan_type != "ovary_us_otu":
            logger.error("--official-split is only available for ovary_us_otu")
            return 1
        try:
            print(json.dumps(split_mmotu_official(args.source, args.dest), indent=2))
        except (FileNotFoundError, FileExistsError, ValueError) as exc:
            logger.error("%s", exc)
            return 1
        return 0
    try:
        counts = IMPORTERS[args.scan_type](args.source, args.dest)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        logger.error("%s", exc)
        return 1
    scan = SCAN_TYPES[args.scan_type]
    missing = [c for c in scan.class_names if not counts.get(c)]
    print(json.dumps({"scan_type": scan.key, "counts": dict(counts), "total": sum(counts.values()),
                      "classes_without_images": missing}, indent=2))
    if missing:
        logger.warning("Classes with no images: %s (prepare_dataset needs every class folder)", missing)
    return 0


if __name__ == "__main__":
    sys.exit(main())
