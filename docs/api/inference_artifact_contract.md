# SkinSight AI — Inference Artifact & API Handoff Contract

This document defines the exact handoff boundary between:
- **Antigravity (AI research & ML):** produces versioned model artifact bundles.
- **Codex (FastAPI backend & Flutter):** loads the approved bundle behind `/api/v1/predict`.

> **Rule:** Neither side silently edits the other's code. No fake/placeholder AI predictions in production endpoints.

## Required Artifact Bundle (Per Released Model Version)
Stored outside Git (e.g., external artifact storage / release bucket) and referenced by version ID:

1. `model.pt` (or `model.pkl` / `model.joblib` for classical heads) — trained weights.
2. `class_mapping.json` — ordered `0..20` mapping from `class_id`, `canonical_name`, `display_name`, `is_composite`, and `risk_tier`.
3. `preprocessing_config.json` — input size (`224x224`), RGB normalization mean/std, CLAHE flag/params, and IQA thresholds.
4. `calibration_thresholds.json` — frozen validation temperature `T`, OOD method (`msp` / `energy` / `mahalanobis`), threshold `tau`, and low-confidence abstention cutoff.
5. `dataset_manifest_sha256.json` — SHA-256 checksums of `train_manifest.csv`, `val_manifest.csv`, `test_manifest.csv`, plus audit version.
6. `metrics.json` & `confusion_matrix.csv` — untouched test-set metrics and per-class precision/recall/F1.
7. `training_config.json` & `random_seed.txt` — full reproducibility metadata.

## FastAPI `/api/v1/predict` Execution Order
1. Validate upload (MIME type, max size, safe decoding).
2. EXIF-normalize & run IQA gate (`PASS` / `ENHANCE` / `REJECT`).
3. If `REJECT`, return HTTP 200 (or 422 per API contract) with `status: "rejected"`, `quality.warnings`, and **no** disease label.
4. Apply `preprocessing_config.json` (optional CLAHE, resize `224x224`, normalize).
5. Run inference + Temperature Scaling (`T`).
6. Compute OOD score against `tau`.
7. If `is_unknown == true`, set `rejection.is_unknown: true` and `rejection.reason` (do **not** present the argmax class as a confirmed condition).
8. Always attach the non-clinical disclaimer string and top alternatives.

## Reference JSON Schema
Matches the Master Implementation Blueprint:
```json
{
  "request_id": "uuid",
  "status": "success",
  "quality": {
    "status": "pass",
    "warnings": []
  },
  "prediction": {
    "class_id": "class_00",
    "class_name": "Display Name",
    "confidence": 0.0
  },
  "alternatives": [
    {
      "class_name": "Alternative Name",
      "confidence": 0.0
    }
  ],
  "rejection": {
    "is_unknown": false,
    "reason": null
  },
  "model": {
    "name": "skinsight_fusion",
    "version": "1.0"
  },
  "disclaimer": "This is an experimental screening result, not a medical diagnosis."
}
```
