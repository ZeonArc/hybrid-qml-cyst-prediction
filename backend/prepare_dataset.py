"""Build dataset/{train,val,test}/{Normal,Cyst,Tumor} from a raw class-folder download.

    python -m backend.prepare_dataset --source D:/raw/CT-KIDNEY --dest dataset

Why not a random file split?  Public CT collections (for example the Kaggle "CT KIDNEY DATASET:
Normal-Cyst-Tumor and Stone") contain no patient identifiers and many near-identical slices.
A random split would put copies of the same slice into train and test and inflate the scores.
This script therefore

  1. decodes every image (corrupt files are skipped and counted),
  2. groups exact duplicates (SHA-1) and near-duplicates (256-bit dHash, Hamming <= --near-threshold),
     and optionally images sharing an identifier captured by --group-regex (e.g. a patient id),
  3. assigns whole groups to a split, stratified by class as closely as the groups allow.

Patient-level separation is only guaranteed if patient ids are available through --group-regex.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import random
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Sequence

from . import config
from .dataset import NEAR_DUP_THRESHOLD, dhash, find_near_duplicate_pairs, list_images
from .gradcam_utils import InvalidImageError, decode_image
from .scan_types import DEFAULT_SCAN_TYPE, SCAN_TYPES, get_scan_type

logger = logging.getLogger("prepare_dataset")


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, a: int) -> int:
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def assign_groups(groups: list[list[int]], labels: Sequence[int], fractions: dict[str, float], seed: int,
                  num_classes: int) -> dict[int, str]:
    """Greedy group-aware stratified assignment. Returns {group_index: split}."""
    rng = random.Random(seed)
    totals = [0] * num_classes
    for g in groups:
        for i in g:
            totals[labels[i]] += 1
    target = {s: [totals[c] * f for c in range(num_classes)] for s, f in fractions.items()}
    current = {s: [0] * num_classes for s in fractions}
    order = list(range(len(groups)))
    rng.shuffle(order)
    order.sort(key=lambda gi: -len(groups[gi]))  # place big groups first (stable after shuffle)
    assignment: dict[int, str] = {}
    for gi in order:
        counts = [0] * num_classes
        for i in groups[gi]:
            counts[labels[i]] += 1

        def deficit(split: str) -> float:
            return sum(
                counts[c] * (target[split][c] - current[split][c]) / max(target[split][c], 1.0)
                for c in range(num_classes) if counts[c]
            )

        best = max(fractions, key=lambda s: (deficit(s), rng.random()))
        assignment[gi] = best
        for c in range(num_classes):
            current[best][c] += counts[c]
    return assignment


def prepare(source: Path, dest: Path, class_map: dict[str, str], val: float, test: float, seed: int,
            near_threshold: int, group_regex: str | None, mode: str, force: bool,
            class_names: tuple[str, ...] = config.CLASS_NAMES) -> dict:
    if not 0 < val + test < 1:
        raise ValueError("--val + --test must be between 0 and 1")
    fractions = {"train": 1 - val - test, "val": val, "test": test}

    files: list[Path] = []
    labels: list[int] = []
    for label, name in enumerate(class_names):
        folder = source / class_map.get(name, name)
        if not folder.is_dir():
            raise FileNotFoundError(f"Class folder '{folder}' not found (use --class-map {name}=<folder name>)")
        found = list_images(folder)
        logger.info("%-7s %d files in %s", name, len(found), folder.name)
        files += found
        labels += [label] * len(found)
    ignored = sorted(p.name for p in source.iterdir() if p.is_dir() and p.name not in class_map.values()
                     and p.name not in class_names)
    if ignored:
        logger.info("Ignoring other folders: %s", ignored)

    keep, hashes, shas = [], [], []
    skipped = []
    for idx, path in enumerate(files):
        try:
            raw = path.read_bytes()
            img = decode_image(raw)
        except (InvalidImageError, OSError):
            skipped.append(str(path))
            continue
        keep.append(idx)
        hashes.append(dhash(img))
        shas.append(hashlib.sha1(raw).hexdigest())
    files = [files[i] for i in keep]
    labels = [labels[i] for i in keep]
    logger.info("%d readable images, %d corrupt/unreadable skipped", len(files), len(skipped))

    uf = UnionFind(len(files))
    first_by_sha: dict[str, int] = {}
    for i, s in enumerate(shas):
        if s in first_by_sha:
            uf.union(first_by_sha[s], i)
        else:
            first_by_sha[s] = i
    n_near = 0
    for i, j, _ in find_near_duplicate_pairs(hashes, near_threshold):
        uf.union(i, j)
        n_near += 1
    if group_regex:
        pattern = re.compile(group_regex)
        first_by_key: dict[str, int] = {}
        for i, p in enumerate(files):
            m = pattern.search(p.name)
            if m:
                key = m.group(1) if m.groups() else m.group(0)
                if key in first_by_key:
                    uf.union(first_by_key[key], i)
                else:
                    first_by_key[key] = i
    members: dict[int, list[int]] = defaultdict(list)
    for i in range(len(files)):
        members[uf.find(i)].append(i)
    groups = list(members.values())
    logger.info("%d groups from %d images (%d near-duplicate pairs merged)", len(groups), len(files), n_near)

    assignment = assign_groups(groups, labels, fractions, seed, len(class_names))

    for split in fractions:
        for name in class_names:
            target = dest / split / name
            target.mkdir(parents=True, exist_ok=True)
            if any(target.iterdir()) and not force:
                raise FileExistsError(f"{target} is not empty; use --force to add files anyway")

    counts: dict[str, dict[str, int]] = {s: {n: 0 for n in class_names} for s in fractions}
    manifest_rows = []
    for gi, group in enumerate(groups):
        split = assignment[gi]
        for i in group:
            name = class_names[labels[i]]
            out = dest / split / name / files[i].name
            if out.exists():  # same filename in different source sub-folders
                tag = hashlib.sha1(str(files[i]).encode()).hexdigest()[:8]
                out = out.with_name(f"{files[i].stem}_{tag}{files[i].suffix}")
            if mode == "hardlink":
                try:
                    os.link(files[i], out)
                except OSError:
                    shutil.copy2(files[i], out)
            else:
                shutil.copy2(files[i], out)
            counts[split][name] += 1
            manifest_rows.append({"file": out.name, "class": name, "split": split, "group": gi})

    summary = {
        "seed": seed, "class_names": list(class_names), "fractions": fractions, "near_threshold": near_threshold, "group_regex": group_regex,
        "n_images": len(files), "n_groups": len(groups), "skipped_unreadable": skipped, "counts": counts,
        "note": "Groups = exact/near duplicates (+ optional regex ids). No patient ids were used unless group_regex is set.",
    }
    (dest / "split_manifest.json").write_text(json.dumps({"summary": summary, "files": manifest_rows}, indent=1),
                                              encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Create a leakage-aware train/val/test split from raw class folders.")
    ap.add_argument("--source", type=Path, required=True, help="folder containing one sub-folder per class")
    ap.add_argument("--scan-type", default=DEFAULT_SCAN_TYPE, choices=list(SCAN_TYPES),
                    help="class list and default destination")
    ap.add_argument("--dest", type=Path, default=None, help="default: the scan type's dataset folder")
    ap.add_argument("--class-map", nargs="*", default=[], metavar="OURS=THEIRS",
                    help="map our class name to the source folder name, e.g. Cyst=cyst_images")
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--near-threshold", type=int, default=NEAR_DUP_THRESHOLD,
                    help="max Hamming distance (of 256 bits) treated as duplicate; default 8 chosen from CT-Kidney data")
    ap.add_argument("--group-regex", default=None, help="regex whose first group is a patient/study id in the filename")
    ap.add_argument("--mode", choices=["copy", "hardlink"], default="copy")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        class_map = dict(item.split("=", 1) for item in args.class_map)
        scan = get_scan_type(args.scan_type)
        summary = prepare(args.source, args.dest or scan.data_dir, class_map, args.val, args.test, args.seed,
                          args.near_threshold, args.group_regex, args.mode, args.force, scan.class_names)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        logger.error("%s", exc)
        return 1
    print(json.dumps({k: summary[k] for k in ("n_images", "n_groups", "counts")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
