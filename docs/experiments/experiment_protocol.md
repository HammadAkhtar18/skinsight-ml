# SkinSight AI — Reproducible Experiment & Evaluation Protocol

## Core Rules
1. **No training before audit:** All runs require verified leakage-free `train_manifest.csv`, `val_manifest.csv`, and `test_manifest.csv` with zero SHA-256 and `cluster_id` overlap.
2. **Model selection on `val` only:** Hyperparameters, early stopping, Temperature Scaling `T`, and OOD threshold `tau` are fit strictly on the validation set.
3. **Single-shot untouched `test` evaluation:** Report final test metrics once the winning pipeline is frozen.
4. **No fabricated targets or clinical claims:** Never invent accuracy targets, fabricate metrics, or claim clinical validation.

## Required Metrics (Per Model & Per Ablation)
- **Primary:** Macro F1-score, Balanced Accuracy
- **Per-class:** Precision, Recall, F1, Support (especially minority classes & composite cancer classes)
- **Diagnostic:** 21×21 Confusion Matrix (explicitly inspect `atopic_dermatitis` vs `eczema` and `herpes_hpv_std` vs `warts_molluscum_viral`)
- **Ranking:** One-vs-Rest Macro ROC-AUC
- **Calibration:** NLL, Brier Score, ECE (15 bins), MCE, Reliability Diagram (pre- vs post-Temperature Scaling)
- **OOD Rejection:** AUROC, FPR@95%TPR, Selective Risk–Coverage curve
- **Efficiency:** Mean & p95 inference latency (ms/image) on CPU (deployment proxy) and GPU

## MLflow Logging Checklist
Every run must log:
- `git_commit` SHA
- `seed`
- `manifest_sha256` (`train`, `val`, `test`)
- `enhance_clahe` flag and IQA thresholds
- Model architecture / hyperparameters
- Validation & final test metrics JSON + confusion matrix CSV
