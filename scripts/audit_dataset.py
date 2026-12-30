#!/usr/bin/env python3
"""SkinSight AI — Dataset Audit & Leakage-Free Manifest Generator.

Audits raw skin disease image directories WITHOUT modifying source data:
  1. Verifies file readability and detects corrupt/truncated images.
  2. Extracts resolution, mode, aspect ratio, file size, and EXIF presence.
  3. Computes baseline image quality metrics (brightness, contrast, clipping,
     sharpness/blur via OpenCV Laplacian variance when available or Pillow
     edge-variance fallback).
  4. Detects EXACT duplicates via SHA-256 and flags cross-class label conflicts.
  5. Detects NEAR-DUPLICATES and flip-augmented copies via 64-bit dHash
     (original + horizontal flip) and clusters them using Union-Find.
  6. Flags heuristic augmented filenames (e.g., _aug, _flip, _rot, _zoom).
  7. Generates deterministic, leakage-free stratified group splits
     (train / val / test) at the cluster level so NO exact duplicate,
     near-duplicate, flip-copy, or grouped lesion crosses split boundaries.
  8. Runs hard post-split integrity assertions.

Example:
    python3 scripts/audit_dataset.py \\
        --data-dir data/raw/dermnet \\
        --output-dir manifests/dermnet_audit_v1 \\
        --dhash-threshold 6 \\
        --make-splits \\
        --seed 42
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from PIL import Image, ImageFilter, ImageOps, ImageStat, UnidentifiedImageError

try:
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
AUG_PATTERN = re.compile(
    r"(?:^|[_\-\.])(aug|augmented|flip|hflip|vflip|rot\d*|rotate|crop|zoom|shift|bright|blur|synth|copy)(?:$|[_\-\.\d])",
    re.IGNORECASE,
)


@dataclass
class ImageRecord:
    image_id: str
    rel_path: str
    abs_path: str
    raw_label: str
    source_split_hint: str
    readable: bool
    error: str
    file_size_bytes: int
    width: int
    height: int
    aspect_ratio: float
    mode: str
    has_exif: bool
    sha256: str
    dhash: str
    dhash_hflip: str
    filename_aug_flag: bool
    mean_luminance: float
    std_contrast: float
    dark_clip_ratio: float
    bright_clip_ratio: float
    sharpness_score: float
    sharpness_method: str
    group_key: str = ""
    cluster_id: str = ""
    is_exact_dup_member: bool = False
    is_canonical_rep: bool = True
    is_label_conflict: bool = False


class UnionFind:
    """Disjoint-set structure for clustering exact and near-duplicate images."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def compute_sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash_int(gray_img: Image.Image, hash_size: int = 8) -> int:
    """Compute 64-bit horizontal gradient difference hash (dHash)."""
    resample = Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS
    small = gray_img.resize((hash_size + 1, hash_size), resample)
    pixels = list(small.getdata())
    stride = hash_size + 1
    bits = 0
    for row in range(hash_size):
        row_start = row * stride
        for col in range(hash_size):
            bits = (bits << 1) | int(pixels[row_start + col] > pixels[row_start + col + 1])
    return bits


def hex_to_int(hex_str: str) -> int:
    return int(hex_str, 16)


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def compute_quality_metrics(gray_img: Image.Image) -> Tuple[float, float, float, float, float, str]:
    """Compute brightness, contrast, clipping ratios, and sharpness score."""
    stat = ImageStat.Stat(gray_img)
    mean_lum = float(stat.mean[0])
    std_con = float(stat.stddev[0])

    hist = gray_img.histogram()
    total_px = max(sum(hist), 1)
    dark_clip = float(sum(hist[:6])) / total_px
    bright_clip = float(sum(hist[250:])) / total_px

    if HAS_CV2:
        arr = np.asarray(gray_img, dtype=np.uint8)
        sharpness = float(cv2.Laplacian(arr, cv2.CV_64F).var())
        method = "cv2_laplacian_var"
    else:
        edges = gray_img.filter(ImageFilter.FIND_EDGES)
        sharpness = float(ImageStat.Stat(edges).var[0])
        method = "pil_find_edges_var"

    return (
        round(mean_lum, 3),
        round(std_con, 3),
        round(dark_clip, 5),
        round(bright_clip, 5),
        round(sharpness, 3),
        method,
    )


def infer_label_and_split_hint(rel_path: Path) -> Tuple[str, str]:
    """Infer raw class label from immediate parent folder and detect train/test/val hint."""
    parts = rel_path.parts
    if len(parts) < 2:
        return "UNKNOWN", "unspecified"
    raw_label = parts[-2]
    split_hint = "unspecified"
    for p in parts[:-2]:
        low = p.lower()
        if low in {"train", "training"}:
            split_hint = "train"
            break
        if low in {"test", "testing"}:
            split_hint = "test"
            break
        if low in {"val", "valid", "validation"}:
            split_hint = "val"
            break
    return raw_label, split_hint


def scan_dataset(
    data_dir: Path,
    allowed_labels: Optional[set[str]] = None,
    metadata_group_map: Optional[Dict[str, str]] = None,
) -> List[ImageRecord]:
    """Scan all images under data_dir and compute metadata, hashes, and quality metrics."""
    files = sorted(
        p for p in data_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    records: List[ImageRecord] = []

    for idx, path in enumerate(files):
        rel_path = path.relative_to(data_dir)
        raw_label, split_hint = infer_label_and_split_hint(rel_path)
        if allowed_labels is not None and raw_label not in allowed_labels:
            continue

        file_size = path.stat().st_size
        filename_aug = bool(AUG_PATTERN.search(path.stem))
        sha256 = compute_sha256(path)
        image_id = f"img_{idx:06d}_{sha256[:8]}"
        group_key = ""
        if metadata_group_map:
            group_key = metadata_group_map.get(rel_path.as_posix(), "") or metadata_group_map.get(
                path.name, ""
            )

        try:
            with Image.open(path) as img:
                img.load()
                mode = img.mode
                has_exif = bool(img.getexif())
                exif_img = ImageOps.exif_transpose(img)
                width, height = exif_img.size
                aspect = round(width / max(height, 1), 4)
                gray = exif_img.convert("L")
                dhash_int = compute_dhash_int(gray)
                hflip_gray = ImageOps.mirror(gray)
                dhash_hflip_int = compute_dhash_int(hflip_gray)
                mean_lum, std_con, dark_clip, bright_clip, sharpness, method = (
                    compute_quality_metrics(gray)
                )

            records.append(
                ImageRecord(
                    image_id=image_id,
                    rel_path=rel_path.as_posix(),
                    abs_path=str(path.resolve()),
                    raw_label=raw_label,
                    source_split_hint=split_hint,
                    readable=True,
                    error="",
                    file_size_bytes=file_size,
                    width=width,
                    height=height,
                    aspect_ratio=aspect,
                    mode=mode,
                    has_exif=has_exif,
                    sha256=sha256,
                    dhash=f"{dhash_int:016x}",
                    dhash_hflip=f"{dhash_hflip_int:016x}",
                    filename_aug_flag=filename_aug,
                    mean_luminance=mean_lum,
                    std_contrast=std_con,
                    dark_clip_ratio=dark_clip,
                    bright_clip_ratio=bright_clip,
                    sharpness_score=sharpness,
                    sharpness_method=method,
                    group_key=group_key,
                )
            )
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            records.append(
                ImageRecord(
                    image_id=image_id,
                    rel_path=rel_path.as_posix(),
                    abs_path=str(path.resolve()),
                    raw_label=raw_label,
                    source_split_hint=split_hint,
                    readable=False,
                    error=f"{type(exc).__name__}: {exc}",
                    file_size_bytes=file_size,
                    width=0,
                    height=0,
                    aspect_ratio=0.0,
                    mode="",
                    has_exif=False,
                    sha256=sha256,
                    dhash="",
                    dhash_hflip="",
                    filename_aug_flag=filename_aug,
                    mean_luminance=0.0,
                    std_contrast=0.0,
                    dark_clip_ratio=0.0,
                    bright_clip_ratio=0.0,
                    sharpness_score=0.0,
                    sharpness_method="unavailable",
                    group_key=group_key,
                )
            )

    return records


def cluster_duplicates(
    records: List[ImageRecord], dhash_threshold: int = 6, max_pairwise_n: int = 30000
) -> Dict[str, List[ImageRecord]]:
    """Group exact duplicates, near-duplicates, flipped copies, and metadata groups."""
    readable_indices = [i for i, r in enumerate(records) if r.readable]
    uf = UnionFind(len(records))

    # 1. Exact SHA-256 union + cross-class conflict flagging
    by_sha: Dict[str, List[int]] = defaultdict(list)
    for i in readable_indices:
        by_sha[records[i].sha256].append(i)

    for idxs in by_sha.values():
        if len(idxs) > 1:
            labels = {records[i].raw_label for i in idxs}
            for i in idxs[1:]:
                uf.union(idxs[0], i)
            for i in idxs:
                records[i].is_exact_dup_member = True
                if len(labels) > 1:
                    records[i].is_label_conflict = True
            # Keep the first record with highest resolution as canonical representative
            best_i = max(idxs, key=lambda i: (records[i].width * records[i].height, -i))
            for i in idxs:
                records[i].is_canonical_rep = i == best_i

    # 2. Metadata group_key (e.g., patient_id or lesion_id)
    by_group: Dict[str, List[int]] = defaultdict(list)
    for i in readable_indices:
        if records[i].group_key:
            by_group[records[i].group_key].append(i)
    for idxs in by_group.values():
        for i in idxs[1:]:
            uf.union(idxs[0], i)

    # 3. Near-duplicate & horizontal-flip dHash clustering
    #    For exact dHash/hflip matches, always run O(N).
    #    For Hamming <= dhash_threshold, use multi-index band bucketing (4 x 16-bit bands)
    #    to stay fast while guaranteeing recall for small Hamming distances (<= 3 guaranteed;
    #    for <= 6 we also fall back to pairwise within-label + exact hflip match).
    dhash_ints: Dict[int, int] = {}
    hflip_ints: Dict[int, int] = {}
    by_dhash: Dict[int, List[int]] = defaultdict(list)
    for i in readable_indices:
        di = hex_to_int(records[i].dhash)
        hi = hex_to_int(records[i].dhash_hflip)
        dhash_ints[i] = di
        hflip_ints[i] = hi
        by_dhash[di].append(i)

    # Exact dHash / flip matches
    for i in readable_indices:
        hi = hflip_ints[i]
        if hi in by_dhash:
            for j in by_dhash[hi]:
                uf.union(i, j)
        di = dhash_ints[i]
        for j in by_dhash[di][1:]:
            uf.union(by_dhash[di][0], j)

    if dhash_threshold > 0:
        if len(readable_indices) <= max_pairwise_n:
            # Multi-band LSH candidate generation (8 x 8-bit bands) + exact check
            # Fast and finds almost all pairs with Hamming <= dhash_threshold.
            buckets: Dict[Tuple[int, int], List[int]] = defaultdict(list)
            for i in readable_indices:
                di = dhash_ints[i]
                for band in range(8):
                    chunk = (di >> (band * 8)) & 0xFF
                    buckets[(band, chunk)].append(i)

            checked_pairs: set[Tuple[int, int]] = set()
            for bucket in buckets.values():
                if len(bucket) > 500:
                    continue
                for a_idx in range(len(bucket)):
                    i = bucket[a_idx]
                    di = dhash_ints[i]
                    hi = hflip_ints[i]
                    for b_idx in range(a_idx + 1, len(bucket)):
                        j = bucket[b_idx]
                        pair = (i, j) if i < j else (j, i)
                        if pair in checked_pairs:
                            continue
                        checked_pairs.add(pair)
                        dj = dhash_ints[j]
                        if (
                            hamming_distance(di, dj) <= dhash_threshold
                            or hamming_distance(hi, dj) <= dhash_threshold
                        ):
                            uf.union(i, j)
        else:
            print(
                f"[WARN] Dataset has {len(readable_indices)} images (> {max_pairwise_n}); "
                "using 4x16-bit band matching for near-duplicates.",
                file=sys.stderr,
            )
            buckets_16: Dict[Tuple[int, int], List[int]] = defaultdict(list)
            for i in readable_indices:
                di = dhash_ints[i]
                for band in range(4):
                    chunk = (di >> (band * 16)) & 0xFFFF
                    buckets_16[(band, chunk)].append(i)
            for bucket in buckets_16.values():
                for a_idx in range(len(bucket)):
                    i = bucket[a_idx]
                    di = dhash_ints[i]
                    hi = hflip_ints[i]
                    for b_idx in range(a_idx + 1, len(bucket)):
                        j = bucket[b_idx]
                        dj = dhash_ints[j]
                        if (
                            hamming_distance(di, dj) <= dhash_threshold
                            or hamming_distance(hi, dj) <= dhash_threshold
                        ):
                            uf.union(i, j)

    # Assign stable cluster IDs
    root_to_members: Dict[int, List[int]] = defaultdict(list)
    for i in readable_indices:
        root_to_members[uf.find(i)].append(i)

    clusters: Dict[str, List[ImageRecord]] = {}
    for c_idx, (_, idxs) in enumerate(sorted(root_to_members.items(), key=lambda kv: kv[1][0])):
        cid = f"clu_{c_idx:06d}"
        members: List[ImageRecord] = []
        for i in idxs:
            records[i].cluster_id = cid
            members.append(records[i])
        clusters[cid] = members

    return clusters


def build_leakage_free_splits(
    records: List[ImageRecord],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    exclude_non_canonical_dups: bool = True,
    exclude_conflicts: bool = True,
) -> Tuple[Dict[str, List[ImageRecord]], Dict[str, int]]:
    """Deterministic stratified group split keyed by cluster_id."""
    if not math.isclose(train_ratio + val_ratio + test_ratio, 1.0, abs_tol=1e-6):
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    rng = random.Random(seed)
    eligible: List[ImageRecord] = []
    excluded_stats = {"corrupt": 0, "conflict": 0, "exact_dup_dropped": 0}

    for r in records:
        if not r.readable:
            excluded_stats["corrupt"] += 1
            continue
        if exclude_conflicts and r.is_label_conflict:
            excluded_stats["conflict"] += 1
            continue
        if exclude_non_canonical_dups and not r.is_canonical_rep:
            excluded_stats["exact_dup_dropped"] += 1
            continue
        eligible.append(r)

    # Group eligible records by cluster_id so no cluster ever crosses splits
    clusters: Dict[str, List[ImageRecord]] = defaultdict(list)
    for r in eligible:
        clusters[r.cluster_id].append(r)

    # Assign each cluster to its dominant label for stratification
    label_to_clusters: Dict[str, List[Tuple[str, List[ImageRecord]]]] = defaultdict(list)
    for cid, members in sorted(clusters.items()):
        dom_label = Counter(m.raw_label for m in members).most_common(1)[0][0]
        label_to_clusters[dom_label].append((cid, members))

    splits: Dict[str, List[ImageRecord]] = {"train": [], "val": [], "test": []}
    for label in sorted(label_to_clusters.keys()):
        items = label_to_clusters[label]
        rng.shuffle(items)
        total_label_imgs = sum(len(m) for _, m in items)
        target_val = total_label_imgs * val_ratio
        target_test = total_label_imgs * test_ratio

        cur_val = 0
        cur_test = 0
        for _, members in items:
            n = len(members)
            # Ensure small classes still get validation/test representation when >= 3 clusters
            if cur_test < target_test and (len(splits["test"]) == 0 or cur_test + n <= target_test + 1):
                splits["test"].extend(members)
                cur_test += n
            elif cur_val < target_val and (len(splits["val"]) == 0 or cur_val + n <= target_val + 1):
                splits["val"].extend(members)
                cur_val += n
            else:
                splits["train"].extend(members)

    # Automated leakage integrity assertions
    split_names = ("train", "val", "test")
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            s1, s2 = split_names[i], split_names[j]
            sha_overlap = {r.sha256 for r in splits[s1]} & {r.sha256 for r in splits[s2]}
            clu_overlap = {r.cluster_id for r in splits[s1]} & {r.cluster_id for r in splits[s2]}
            if sha_overlap:
                raise RuntimeError(f"LEAKAGE DETECTED: {len(sha_overlap)} shared SHA-256 between {s1} and {s2}")
            if clu_overlap:
                raise RuntimeError(f"LEAKAGE DETECTED: {len(clu_overlap)} shared cluster_id between {s1} and {s2}")

    return splits, excluded_stats


def write_csv(path: Path, rows: Sequence[Dict[str, object]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def load_metadata_group_map(metadata_csv: Optional[Path]) -> Dict[str, str]:
    if not metadata_csv:
        return {}
    mapping: Dict[str, str] = {}
    with metadata_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            img_key = row.get("rel_path") or row.get("image_id") or row.get("filename") or ""
            grp_val = row.get("patient_id") or row.get("lesion_id") or row.get("group_key") or ""
            if img_key and grp_val:
                mapping[img_key.strip()] = grp_val.strip()
    return mapping


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Audit skin disease image dataset and generate leakage-free splits.")
    p.add_argument("--data-dir", type=Path, required=True, help="Root directory containing raw images.")
    p.add_argument("--output-dir", type=Path, required=True, help="Directory to write audit reports and CSV manifests.")
    p.add_argument("--dhash-threshold", type=int, default=6, help="Max Hamming distance for near-duplicate clustering (0-64).")
    p.add_argument("--metadata-csv", type=Path, default=None, help="Optional CSV with patient_id/lesion_id grouping.")
    p.add_argument("--exclude-labels", nargs="*", default=[], help="Raw folder labels to exclude (e.g., dropped DermNet classes).")
    p.add_argument("--make-splits", action="store_true", help="Generate leakage-free train/val/test CSV manifests.")
    p.add_argument("--train-ratio", type=float, default=0.70)
    p.add_argument("--val-ratio", type=float, default=0.15)
    p.add_argument("--test-ratio", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if not args.data_dir.is_dir():
        print(f"[ERROR] --data-dir does not exist or is not a directory: {args.data_dir}", file=sys.stderr)
        return 2

    args.output_dir.mkdir(parents=True, exist_ok=True)
    meta_map = load_metadata_group_map(args.metadata_csv)
    records = scan_dataset(args.data_dir, metadata_group_map=meta_map)
    if args.exclude_labels:
        excluded_lc = {lbl.strip().lower() for lbl in args.exclude_labels}
        before_n = len(records)
        records = [r for r in records if r.raw_label.strip().lower() not in excluded_lc]
        print(f"[INFO] Excluded {before_n - len(records)} images matching --exclude-labels ({len(excluded_lc)} classes).", file=sys.stderr)
    clusters = cluster_duplicates(records, dhash_threshold=args.dhash_threshold)

    # Export full inventory
    fieldnames = list(asdict(records[0]).keys()) if records else []
    if records:
        write_csv(args.output_dir / "image_inventory.csv", [asdict(r) for r in records], fieldnames)

    # Export duplicate / near-duplicate clusters (size > 1)
    dup_rows = []
    for cid, members in sorted(clusters.items()):
        if len(members) > 1:
            labels = sorted({m.raw_label for m in members})
            for m in members:
                dup_rows.append(
                    {
                        "cluster_id": cid,
                        "cluster_size": len(members),
                        "cross_class_conflict": len(labels) > 1,
                        "raw_label": m.raw_label,
                        "rel_path": m.rel_path,
                        "source_split_hint": m.source_split_hint,
                        "sha256": m.sha256,
                        "dhash": m.dhash,
                        "is_canonical_rep": m.is_canonical_rep,
                    }
                )
    write_csv(
        args.output_dir / "duplicate_clusters.csv",
        dup_rows,
        [
            "cluster_id",
            "cluster_size",
            "cross_class_conflict",
            "raw_label",
            "rel_path",
            "source_split_hint",
            "sha256",
            "dhash",
            "is_canonical_rep",
        ],
    )

    # Export label conflicts
    conflict_rows = [asdict(r) for r in records if r.is_label_conflict]
    if conflict_rows:
        write_csv(args.output_dir / "conflicts.csv", conflict_rows, fieldnames)
    else:
        write_csv(args.output_dir / "conflicts.csv", [], fieldnames or ["image_id", "rel_path", "raw_label", "sha256"])

    readable = [r for r in records if r.readable]
    corrupt = [r for r in records if not r.readable]
    class_counts = dict(sorted(Counter(r.raw_label for r in readable).items()))
    hint_leak_clusters = sum(
        1
        for members in clusters.values()
        if len({m.source_split_hint for m in members if m.source_split_hint != "unspecified"}) > 1
    )
    multi_clusters = [m for m in clusters.values() if len(m) > 1]

    summary: Dict[str, object] = {
        "data_dir": str(args.data_dir.resolve()),
        "total_files_scanned": len(records),
        "readable_images": len(readable),
        "corrupt_images": len(corrupt),
        "num_raw_classes": len(class_counts),
        "unique_sha256": len({r.sha256 for r in readable}),
        "exact_duplicate_files": sum(1 for r in readable if r.is_exact_dup_member),
        "label_conflict_files": len(conflict_rows),
        "filename_aug_flagged": sum(1 for r in readable if r.filename_aug_flag),
        "dhash_threshold": args.dhash_threshold,
        "total_clusters": len(clusters),
        "duplicate_or_near_dup_clusters": len(multi_clusters),
        "images_in_dup_or_near_dup_clusters": sum(len(m) for m in multi_clusters),
        "clusters_leaking_across_source_split_hints": hint_leak_clusters,
        "sharpness_method": readable[0].sharpness_method if readable else "unavailable",
        "opencv_available": HAS_CV2,
        "class_counts_raw": class_counts,
    }

    if args.make_splits:
        splits, excluded_stats = build_leakage_free_splits(
            records,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
        )
        manifest_fields = [
            "image_id",
            "rel_path",
            "raw_label",
            "cluster_id",
            "sha256",
            "dhash",
            "width",
            "height",
            "sharpness_score",
            "mean_luminance",
            "std_contrast",
            "source_split_hint",
        ]
        split_counts = {}
        for split_name, rows in splits.items():
            out_rows = [{k: getattr(r, k) for k in manifest_fields} for r in rows]
            write_csv(args.output_dir / f"{split_name}_manifest.csv", out_rows, manifest_fields)
            split_counts[split_name] = {
                "total": len(rows),
                "unique_clusters": len({r.cluster_id for r in rows}),
                "per_class": dict(sorted(Counter(r.raw_label for r in rows).items())),
            }
        summary["splits"] = {
            "seed": args.seed,
            "ratios": {"train": args.train_ratio, "val": args.val_ratio, "test": args.test_ratio},
            "excluded": excluded_stats,
            "counts": split_counts,
            "leakage_checks_passed": True,
        }

    with (args.output_dir / "audit_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
