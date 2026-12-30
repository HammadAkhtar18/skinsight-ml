#!/usr/bin/env python3
"""Synthetic smoke test for scripts/audit_dataset.py.

Creates a tiny temporary dataset in /tmp (no real medical images) containing:
  - 3 distinct classes with unique gradient/noise patterns
  - 1 exact duplicate leaking across train/ and test/
  - 1 cross-class exact duplicate conflict
  - 1 horizontally flipped augmentation copy
  - 1 corrupt unreadable .jpg file
Asserts that audit_dataset.py detects all issues and produces zero-leakage splits.
"""

from __future__ import annotations

import json
import random
import shutil
import tempfile
from pathlib import Path

from PIL import Image, ImageOps

import audit_dataset


def make_pattern_image(seed: int, size: Tuple[int, int] = (96, 96)) -> Image.Image:
    rng = random.Random(seed)
    img = Image.new("RGB", size)
    px = img.load()
    w, h = size
    for y in range(h):
        for x in range(w):
            r = (x * 2 + y + seed * 37 + rng.randint(-15, 15)) % 256
            g = (x + y * 3 + seed * 73 + rng.randint(-15, 15)) % 256
            b = (x * 4 - y + seed * 113 + rng.randint(-15, 15)) % 256
            px[x, y] = (r, g, b)
    return img


def run_test() -> None:
    tmp_root = Path(tempfile.mkdtemp(prefix="skinsight_audit_test_"))
    try:
        raw_dir = tmp_root / "raw"
        out_dir = tmp_root / "out"
        classes = ["class_a", "class_b", "class_c"]

        # Create 6 unique base images per class in train/
        base_paths = {}
        for c_idx, cls in enumerate(classes):
            d_train = raw_dir / "train" / cls
            d_test = raw_dir / "test" / cls
            d_train.mkdir(parents=True, exist_ok=True)
            d_test.mkdir(parents=True, exist_ok=True)
            for k in range(6):
                img = make_pattern_image(c_idx * 100 + k)
                p = d_train / f"{cls}_{k:02d}.jpg"
                img.save(p, format="JPEG", quality=92)
                base_paths[(cls, k)] = p

        # 1. Inject exact duplicate leaking across train/ and test/
        shutil.copy2(base_paths[("class_a", 0)], raw_dir / "test" / "class_a" / "class_a_00_copy.jpg")

        # 2. Inject cross-class label conflict
        shutil.copy2(base_paths[("class_b", 0)], raw_dir / "train" / "class_c" / "conflict_from_b.jpg")

        # 3. Inject horizontally flipped augmented image
        with Image.open(base_paths[("class_c", 1)]) as im:
            flipped = ImageOps.mirror(im)
            flipped.save(raw_dir / "test" / "class_c" / "class_c_01_hflip_aug.jpg", format="JPEG", quality=92)

        # 4. Inject corrupt file
        (raw_dir / "train" / "class_a" / "corrupt.jpg").write_bytes(b"not-a-valid-jpeg-image")

        rc = audit_dataset.main([
            "--data-dir", str(raw_dir),
            "--output-dir", str(out_dir),
            "--dhash-threshold", "6",
            "--make-splits",
            "--seed", "42",
        ])
        assert rc == 0, f"Expected exit code 0, got {rc}"

        summary = json.loads((out_dir / "audit_summary.json").read_text(encoding="utf-8"))
        assert summary["total_files_scanned"] == 22, summary
        assert summary["readable_images"] == 21, summary
        assert summary["corrupt_images"] == 1, summary
        assert summary["exact_duplicate_files"] == 4, summary  # 2 in exact dup + 2 in conflict
        assert summary["label_conflict_files"] == 2, summary
        assert summary["filename_aug_flagged"] == 2, summary  # _copy and _hflip_aug
        assert summary["clusters_leaking_across_source_split_hints"] >= 2, summary
        assert summary["splits"]["leakage_checks_passed"] is True, summary
        assert summary["splits"]["excluded"]["corrupt"] == 1, summary
        assert summary["splits"]["excluded"]["conflict"] == 2, summary

        print("SYNTHETIC AUDIT SMOKE TEST: ALL ASSERTIONS PASSED")
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    run_test()
