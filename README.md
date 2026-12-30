# SkinSight AI — ML Research & Screening Pipeline

AI-assisted **21-class skin disease screening** FYP workspace (branch: `ml/dataset-audit-pipeline`).

> **Disclaimer:** Academic research/screening prototype only — **not clinically validated** and **not a medical diagnostic device**. Do not modify Flutter or backend application code from this branch. Keep raw datasets and model weights **outside Git**.

## Repository Structure
- `configs/label_mapping_21class.yaml` — Proposed canonical 21-class schema derived from DermNet 23-class + external dataset compatibility rules.
- `scripts/audit_dataset.py` — Corrupt-file check, SHA-256 exact dedup, cross-class conflict detection, 64-bit dHash (original + hflip) near-duplicate clustering, quality metrics, and leakage-free stratified group splits (`70/15/15`).
- `scripts/test_audit_synthetic.py` — Smoke test for `audit_dataset.py` (synthetic data).
- `scripts/test_pipeline_synthetic.py` — Smoke test for IQA, handcrafted features, calibration/OOD, and manifest gate (synthetic data).
- `src/skinsight/iqa.py` — Image Quality Assessment gate (`PASS` / `ENHANCE` / `REJECT`) + LAB-space CLAHE enhancement.
- `src/skinsight/features.py` — Deterministic handcrafted color/texture/edge/grid feature extractor for SVM, Random Forest, KNN, and fusion.
- `src/skinsight/models.py` — PyTorch `SkinSightCustomCNN` (residual-SE + exposed embedding) and `SkinSightFusionNet`.
- `src/skinsight/calibration_ood.py` — Temperature scaling, ECE/MCE/Brier/NLL, MSP & Energy OOD scoring, AUROC, FPR@95%TPR, selective risk–coverage.
- `src/skinsight/train_pipeline.py` — MLflow-ready runner with hard leakage gate blocking training until verified manifests exist.
- `notebooks/01_eda_and_iqa_walkthrough.ipynb` — Dataset audit & IQA visual inspection notebook.

## Quickstart (Once Dataset Archive Is Staged)

```bash
# 1. Stage raw dataset OUTSIDE Git (never commit images)
#    data/raw/dermnet/{train,test}/<raw_class_folder>/*.jpg

# 2. Run dataset audit & generate leakage-free splits
python3 scripts/audit_dataset.py \
  --data-dir data/raw/dermnet \
  --output-dir manifests/dermnet_audit_v1 \
  --dhash-threshold 6 \
  --make-splits \
  --seed 42

# 3. Verify the training gate before launching any experiment
PYTHONPATH=src python3 src/skinsight/train_pipeline.py \
  --manifests-dir manifests/dermnet_audit_v1 \
  --data-dir data/raw/dermnet \
  --mode check_gate

# 4. Install full ML stack (on your training workstation/GPU env)
pip install -r requirements.txt

# 5. Run classical baselines logged to MLflow
PYTHONPATH=src python3 src/skinsight/train_pipeline.py \
  --manifests-dir manifests/dermnet_audit_v1 \
  --data-dir data/raw/dermnet \
  --mode classical
```
