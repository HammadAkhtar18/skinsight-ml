#!/usr/bin/env python3
"""Functional smoke tests for skinsight ML modules (synthetic data only).

IMPORTANT: These tests verify software correctness, numerical stability, and
leakage-gate behavior on synthetic inputs. They do NOT represent clinical or
model accuracy metrics on real skin disease data.
"""

from __future__ import annotations

import math
import random
import shutil
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageFilter

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from skinsight.calibration_ood import (  # noqa: E402
    calibration_metrics,
    energy_id_score,
    fit_temperature,
    msp_id_score,
    ood_auroc_and_fpr95,
    selective_risk_coverage,
)
from skinsight.features import extract_handcrafted_features, get_feature_names  # noqa: E402
from skinsight.iqa import IQAConfig, assess_image_quality, enhance_image  # noqa: E402
from skinsight.train_pipeline import verify_manifest_gate  # noqa: E402

import audit_dataset  # noqa: E402


def _make_sharp_image(size=(256, 256)) -> Image.Image:
    rng = random.Random(7)
    img = Image.new("RGB", size)
    px = img.load()
    for y in range(size[1]):
        for x in range(size[0]):
            checker = 200 if ((x // 8 + y // 8) % 2 == 0) else 60
            px[x, y] = (
                max(0, min(255, checker + rng.randint(-20, 20))),
                max(0, min(255, checker + rng.randint(-20, 20))),
                max(0, min(255, checker + rng.randint(-20, 20))),
            )
    return img


def test_iqa() -> None:
    cfg = IQAConfig()
    sharp = _make_sharp_image((256, 256))
    r_sharp = assess_image_quality(sharp, cfg)
    assert r_sharp.decision in {"PASS", "ENHANCE"}, r_sharp

    tiny = sharp.resize((64, 64))
    r_tiny = assess_image_quality(tiny, cfg)
    assert r_tiny.decision == "REJECT", r_tiny
    assert any("low_resolution" in s for s in r_tiny.reasons), r_tiny

    blurry = sharp.filter(ImageFilter.GaussianBlur(radius=8))
    r_blur = assess_image_quality(blurry, cfg)
    assert r_blur.sharpness_score < r_sharp.sharpness_score, (r_blur, r_sharp)

    enh = enhance_image(sharp, cfg)
    assert enh.size == sharp.size and enh.mode == "RGB"
    print("[OK] iqa.py smoke test passed")


def test_features() -> None:
    img = _make_sharp_image((224, 224))
    vec = extract_handcrafted_features(img)
    names = get_feature_names()
    assert len(vec) == len(names), (len(vec), len(names))
    assert all(math.isfinite(v) for v in vec), "Non-finite feature detected"
    print(f"[OK] features.py smoke test passed (feature_dim={len(vec)})")


def test_calibration_and_ood() -> None:
    rng = random.Random(42)
    # Create synthetic overconfident logits where T > 1 lowers NLL and ECE
    logits_list = []
    labels = []
    for i in range(120):
        y = i % 3
        row = [rng.uniform(-1.0, 1.0) for _ in range(3)]
        if i % 4 == 0:
            # Hard wrong example with overconfident wrong logit
            row[(y + 1) % 3] = 5.0
        else:
            row[y] = 4.5
        logits_list.append(row)
        labels.append(y)

    pre = calibration_metrics(logits_list, labels, temperature=1.0)
    t_opt = fit_temperature(logits_list, labels)
    post = calibration_metrics(logits_list, labels, temperature=t_opt)
    assert post["nll"] <= pre["nll"] + 1e-6, (pre, post, t_opt)

    id_msp = [msp_id_score([5.0, 0.0, 0.0], t_opt) for _ in range(30)]
    ood_msp = [msp_id_score([0.2, 0.1, 0.0], t_opt) for _ in range(30)]
    ood_res = ood_auroc_and_fpr95(id_msp, ood_msp)
    assert ood_res["auroc"] == 1.0 and ood_res["fpr_at_95_tpr"] == 0.0, ood_res

    id_e = [energy_id_score([5.0, 0.0, 0.0], t_opt) for _ in range(30)]
    ood_e = [energy_id_score([0.2, 0.1, 0.0], t_opt) for _ in range(30)]
    e_res = ood_auroc_and_fpr95(id_e, ood_e)
    assert e_res["auroc"] == 1.0, e_res

    rc = selective_risk_coverage([0.9, 0.8, 0.4, 0.2], [1, 1, 1, 0], coverages=(1.0, 0.75, 0.5))
    assert rc[-1]["risk"] == 0.0, rc
    print(f"[OK] calibration_ood.py smoke test passed (t_opt={t_opt}, pre_nll={pre['nll']}, post_nll={post['nll']})")


def test_manifest_gate() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="skinsight_gate_test_"))
    try:
        raw = tmp / "raw"
        out = tmp / "manifests"
        for cls_idx, cls in enumerate(("c0", "c1", "c2")):
            d = raw / cls
            d.mkdir(parents=True)
            for k in range(4):
                img = Image.new("RGB", (64, 64), (cls_idx * 70, k * 50, (cls_idx * 30 + k * 20) % 255))
                img.save(d / f"{cls}_{k}.jpg")
        audit_dataset.main(["--data-dir", str(raw), "--output-dir", str(out), "--make-splits", "--dhash-threshold", "0"])
        info = verify_manifest_gate(out)
        assert sum(info["counts"].values()) == 12, info
        print("[OK] train_pipeline.py manifest gate smoke test passed")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    test_iqa()
    test_features()
    test_calibration_and_ood()
    test_manifest_gate()
    print("ALL PIPELINE MODULE SMOKE TESTS PASSED (SYNTHETIC DATA ONLY)")
