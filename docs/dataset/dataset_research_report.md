# SkinSight AI — Dataset Research Report & Technical Implementation Plan

> [!IMPORTANT]
> **Status:** Research & Design Gate (Pre-Training). Full model training has **not** started and must remain blocked until the selected raw dataset archive is downloaded locally, audited with [`audit_dataset.py`](file:///home/antigravity/skinsight-ml/scripts/audit_dataset.py), and signed off by the FYP team/supervisor.
> **Disclaimer:** SkinSight AI is an academic **AI-assisted screening/triage prototype** — **not** clinically validated and **not** a medical diagnostic device. No model metrics are reported or fabricated here.

---

## 1. Candidate Dataset Comparison (Verified Sources)

Only datasets verified against primary papers, official repositories, or published benchmarks are listed below. **No single public dataset natively ships with an exact, clean, biopsy-proven 21-class clinical schema**; DermNet 23-class is the closest practical match (>10,000 images, clinical RGB photographs, broad non-cancer + cancer disease coverage).

| Dataset | Modality | Reported Raw Size | Original Classes | Source & Primary Reference | License / Access Terms | 21-Class Suitability |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **DermNet 23-Class** (`shubhamgoel27/dermnet`) | Clinical RGB photographs (JPEG, variable low-to-medium res) | **~19,559** reported raw (15,557 train / 4,002 test); **17,826** after exact SHA-256 deduplication ([IROJ 2026](https://irojournals.com/rrrj/article/download/2506/2313/4352)) | **23** composite super-categories | Online atlas `dermnet.com` (re-hosted on Kaggle) | **Restrictive / verify:** Official [DermNet NZ dataset licensing](https://dermnetnz.org/dermatology-image-dataset) charges per-image fees; academic/education attribution terms apply ([image licence](https://dermnetnz.org/image-licence)). Do **not** assume commercial redistribution rights. | **Primary candidate.** Drop 2 documented non-target/catch-all classes → **21 classes**, ~18,502 raw (~16.8k est. post-dedup — *must verify locally*). |
| **Fitzpatrick17k** | Clinical atlas photographs | **16,577** images (11,394–15,306 after cleaning studies) | **114** fine-grained diagnoses (+2 coarser levels) + FST I–VI | [Groh et al., 2021](https://arxiv.org/html/2104.09957) (sources: **12,672 DermNet** + 3,905 Atlas Dermatológico) | `CC BY-NC-SA 3.0` / `4.0` (paper/benchmark notes non-commercial share-alike; atlas terms apply) | **Do NOT blindly merge with DermNet** — massive upstream overlap causes severe leakage. Best for **FST I–VI fairness audit** after cross-dataset pHash deduplication. |
| **SCIN** (Skin Condition Image Network) | Crowdsourced smartphone clinical photos (US search users) | **10,000+** images (~5,749 submissions; 5,631 genuine) | Multi-label weighted differential (up to 3 conditions × confidence 1–5) + eFST/eMST | [Google Health / Stanford, JAMA Network Open 2024](https://github.com/google-research-datasets/scin) | **SCIN Data Use License** (open-access research/education) | **External evaluation & OOD benchmark.** Captures real-world smartphone domain shift and everyday inflammatory/allergic conditions. |
| **HAM10000** | Dermoscopic images | **10,015** images | **7** pigmented lesion classes (`nv`, `mel`, `bkl`, `bcc`, `akiec`, `vasc`, `df`) | [Tschandl et al., 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6091241/) | `CC BY-NC 4.0` (non-commercial) | **Incompatible for direct merge** (dermoscopic modality ≠ clinical smartphone photos; heavy `nv` imbalance: 6,705/10,015). Use for separate dermoscopy ablation or OOD testing. |
| **ISIC 2019** | Dermoscopic images | **25,331** training images | **8** diagnostic categories (+`UNK` in test) | [ISIC Challenge](https://challenge.isic-archive.com/data/) | `CC BY-NC` variants per source collection | **Incompatible for direct merge** (dermoscopic; overlaps with HAM10000). |
| **PAD-UFES-20** | Smartphone clinical lesion photos + 22 metadata features | **2,298** images (1,641 lesions, 1,373 patients) | **6** lesion classes (`ACK`, `BCC`, `MEL`, `NEV`, `SCC`, `SEK`) | [Pacheco et al., 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7479321/) | Research / Mendeley Data terms | **External cross-domain evaluation** for overlapping neoplasm/keratosis classes; too small (6 classes) as primary dataset. |
| **DDI** (Diverse Dermatology Images) | Clinical biopsy-proven photographs | **656** images (570 unique patients) | Benign vs malignant + specific pathology (FST I–II: 208, III–IV: 241, V–VI: 207) | [Daneshjou et al., Sci. Adv. 2022](https://aimi.stanford.edu/datasets/ddi-diverse-dermatology-images) | Stanford AIMI research agreement | **Held-out fairness/robustness audit only** (too small for 21-class training). |
| **SkinDisNet** | Hospital smartphone clinical photos (Bangladesh) | **1,710** original/preprocessed + **11,970** pre-augmented (416 patients) | **6** classes (incl. tinea corporis, seborrheic dermatitis) | [Sultana et al., 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12664407/) | `CC BY-NC 4.0` (academic/research only) | **Good South Asian skin-tone external test** for overlapping classes. **Warning:** Never include its 11,970 pre-augmented images across splits! |
| **SD-198 / SD-260** | Clinical photos (digital camera & mobile) | 6,584 (SD-198) / 20,600 (SD-260) | 198 / 260 fine-grained classes | DermNet-derived academic literature ([PMC8290363](https://pmc.ncbi.nlm.nih.gov/articles/PMC8290363/)) | Academic research only | Too granular & overlaps with DermNet upstream. |

---

## 2. Duplicate, Augmentation & Quality Findings in Literature

Known data-hygiene risks documented across published audits — directly motivating our mandatory audit script:

1. **DermNet 23-class duplicates:** [IROJ (2026)](https://irojournals.com/rrrj/article/download/2506/2313/4352) computed SHA-256 hashes across DermNet 23-class and retained **17,826 unique images** (removing exact duplicates and conflicting cross-class records) — and explicitly noted they did **not** run near-duplicate detection, meaning true unique counts after perceptual clustering will likely be lower still.
2. **Original Kaggle split flaws:** Several published papers using `shubhamgoel27/dermnet` either split naively without hashing or even reused test counts as validation (e.g., [Noor et al., 2025](https://www.scirp.org/journal/paperinformation?paperid=141073) explicitly noted validation matched test size). **Rule:** Pool raw `train/` and `test/` folders first, deduplicate/cluster globally, and build fresh leakage-free splits.
3. **Fitzpatrick17k / CleanPatrick:** [Gröger et al. (2025/2026)](https://arxiv.org/html/2505.11034v2) found **3,556 near-duplicates (21%)** and **3,666 label errors (22%)** out of 15,306 annotated Fitzpatrick17k samples, plus thumbnails/multi-angle copies that leak across naive splits.
4. **SCIN known issues:** The [official SCIN GitHub](https://github.com/google-research-datasets/scin) discloses **15 duplicate images (42 total occurrences)**, **48 gradable cases lacking a skin condition label**, and **1 missing file**.
5. **SkinDisNet pre-augmentation risk:** Ships with **11,970 augmented images derived from only 1,710 originals** (416 patients). Random splitting across the augmented folder produces catastrophic train/test leakage.

---

## 3. Proposed Canonical 21-Class Label Mapping

The full machine-readable mapping is committed in [`label_mapping_21class.yaml`](file:///home/antigravity/skinsight-ml/configs/label_mapping_21class.yaml).

### Dropped 2 Raw DermNet Categories (with Rationale)
| Dropped Raw Category | Reported Raw Count | Rationale |
| :--- | :---: | :--- |
| `Systemic Disease` | 758 (606 tr / 152 te) | Heterogeneous catch-all bucket representing cutaneous signs of unrelated systemic illnesses — high visual entropy degrades calibration and triage utility. |
| `Hair Loss Photos Alopecia and Other Hair Diseases` | 299 (239 tr / 60 te) | Trichology/scalp domain rather than focal skin lesion; small class size and heavy hair occlusion. |

*(Alternative option for supervisor discussion: retain Hair Loss and instead drop `Herpes HPV and Other STDs Photos` due to sensitive anatomical imagery and partial HPV/wart overlap with `Warts Molluscum and Other Viral Infections`.)*

### Retained 21 Canonical Classes
*(Counts below are literature-reported raw Kaggle split figures prior to deduplication; total = **18,502** raw images. Exact verified counts will be populated by running [`audit_dataset.py`](file:///home/antigravity/skinsight-ml/scripts/audit_dataset.py) on the downloaded archive.)*

| ID | Canonical Name | Raw DermNet Category | Reported Train | Reported Test | Raw Total | Flags / Warnings |
| :-: | :--- | :--- | :---: | :---: | :---: | :--- |
| 0 | `acne_rosacea` | Acne and Rosacea Photos | 840 | 312 | 1,152 | Composite |
| 1 | `ak_bcc_malignant` | Actinic Keratosis Basal Cell Carcinoma and Other Malignant Tumors | 1,149 | 288 | 1,437 | **High-risk composite** (urgent referral) |
| 2 | `atopic_dermatitis` | Atopic Dermatitis Photos | 489 | 123 | 612 | **Overlaps clinically with class 5 (`eczema`)** |
| 3 | `bullous_disease` | Bullous Disease Photos | 448 | 113 | 561 | Composite |
| 4 | `bacterial_infections` | Cellulitis Impetigo and other Bacterial Infections | 288 | 73 | 361 | Minority class |
| 5 | `eczema` | Eczema Photos | 1,235 | 309 | 1,544 | **Overlaps with classes 2 & 12** |
| 6 | `exanthems_drug_eruptions` | Exanthems and Drug Eruptions | 404 | 101 | 505 | Composite |
| 7 | `herpes_hpv_std` | Herpes HPV and Other STDs Photos | 405 | 102 | 507 | Sensitive content; **HPV overlaps class 20** |
| 8 | `pigmentation_disorders` | Light Diseases and Disorders of Pigmentation | 568 | 143 | 711 | Composite |
| 9 | `lupus_connective_tissue` | Lupus and Other Connective Tissue Diseases | 420 | 105 | 525 | Composite |
| 10 | `melanoma_nevi_moles` | Melanoma Skin Cancer Nevi and Moles | 463 | 116 | 579 | **Critical composite:** mixes benign nevi + melanoma |
| 11 | `nail_fungus_disease` | Nail Fungus and Other Nail Diseases | 1,040 | 261 | 1,301 | Nail-plate anatomical domain |
| 12 | `contact_dermatitis` | Poison Ivy Photos and Other Contact Dermatitis | 260 | 65 | 325 | Minority class; overlaps eczema |
| 13 | `psoriasis_lichen_planus` | Psoriasis Pictures Lichen Planus and Related Diseases | 1,405 | 352 | 1,757 | Largest class (imbalance ~6.6× vs smallest) |
| 14 | `scabies_infestations` | Scabies Lyme Disease and Other Infestations | 431 | 108 | 539 | Composite |
| 15 | `seborrheic_keratosis_benign` | Seborrheic Keratoses and Other Benign Tumors | 1,371 | 343 | 1,714 | 2nd largest class |
| 16 | `tinea_fungal_infections` | Tinea Ringworm Candidiasis and Other Fungal Infections | 1,300 | 325 | 1,625 | 3rd largest class |
| 17 | `urticaria_hives` | Urticaria Hives | 212 | 53 | 265 | **Smallest class** |
| 18 | `vascular_tumors` | Vascular Tumors | 482 | 121 | 603 | Composite |
| 19 | `vasculitis` | Vasculitis Photos | 416 | 105 | 521 | Composite |
| 20 | `warts_molluscum_viral` | Warts Molluscum and Other Viral Infections | 1,086 | 272 | 1,358 | Partial HPV overlap with class 7 |

---

## 4. Dataset Limitations & Source-Domain Differences

1. **Composite labels prevent single-disease diagnosis claims:** In particular, `melanoma_nevi_moles` mixes benign moles and malignant melanoma, and `ak_bcc_malignant` mixes precancerous actinic keratosis, BCC, and other malignant lesions. Report screening/triage metrics only — never standalone melanoma sensitivity.
2. **Label taxonomy overlap:** `atopic_dermatitis` is a clinical subset of `eczema`; `herpes_hpv_std` and `warts_molluscum_viral` share HPV warts. Monitor pairwise confusion explicitly.
3. **Class imbalance (~6.6:1 raw):** `psoriasis_lichen_planus` (~1,757) vs `urticaria_hives` (~265). Mitigation: class-weighted cross-entropy / focal loss, balanced batch sampling, and reporting **Macro-F1** and **Balanced Accuracy** alongside Top-1/Top-3 accuracy.
4. **No patient or lesion IDs in DermNet:** Unlike PAD-UFES-20 or DDI, DermNet lacks patient identifiers, so even after exact SHA-256 and perceptual dHash clustering, subtle same-patient different-angle images cannot be 100% eliminated. This must be documented as a residual limitation.
5. **Skin-tone underrepresentation (FST IV–VI):** Web dermatology atlases historically skew toward lighter Fitzpatrick skin types (I–III), creating fairness risks for darker skin tones relevant to Pakistan and South Asia. Mitigation: evaluate cross-domain robustness on **DDI**, **SkinDisNet** (Bangladesh), and **SCIN** where overlapping labels exist.
6. **Atlas-to-smartphone domain shift:** DermNet photos are curated clinical education images (often tightly framed), whereas SkinSight AI users capture smartphone photos with variable lighting, motion blur, hair/clothing occlusion, and backgrounds. Mitigation: automated **Image Quality Assessment (IQA)** gate + realistic augmentation + external smartphone test sets.
7. **Licensing ambiguity:** Kaggle mirrors re-host atlas imagery whose upstream rights belong to DermNet/DermNet NZ. Confirm academic-only FYP usage and keep raw images completely outside Git.

---

## 5. Dataset Audit Script & Leakage-Free Manifest Design

Created and verified on branch `ml/dataset-audit-pipeline` in `/home/antigravity/skinsight-ml`:

- [`audit_dataset.py`](file:///home/antigravity/skinsight-ml/scripts/audit_dataset.py) — non-destructive scanner & manifest generator
- [`test_audit_synthetic.py`](file:///home/antigravity/skinsight-ml/scripts/test_audit_synthetic.py) — synthetic smoke test (passed: detects corrupt file, cross-split exact duplicate, cross-class label conflict, horizontally flipped augmentation copy, and enforces zero split overlap)
- [`label_mapping_21class.yaml`](file:///home/antigravity/skinsight-ml/configs/label_mapping_21class.yaml) — canonical 21-class schema + external dataset compatibility policy
- [`.gitignore`](file:///home/antigravity/skinsight-ml/.gitignore) — blocks `data/`, image files, archives, checkpoints, and `mlruns/` from Git

### Split Protocol (70% Train / 15% Val / 15% Test)
```mermaid
flowchart LR
    A["Raw Archive (pool train + test)"] --> B["Corrupt Check & EXIF Normalize"]
    B --> C["SHA-256 Exact Hash + Conflict Flag"]
    C --> D["64-bit dHash (orig + hflip) Union-Find"]
    D --> E["Metadata Group Join (patient/lesion ID if present)"]
    E --> F["Exclude Corrupt, Conflicts & Exact-Dup Copies"]
    F --> G["Stratified Group Split by cluster_id (seed=42)"]
    G --> H["train_manifest.csv (70%)"]
    G --> I["val_manifest.csv (15%)"]
    G --> J["test_manifest.csv (15% LOCKED)"]
    H & I & J --> K["Hard Assertions: 0 SHA-256 & 0 cluster_id overlap"]
```

---

## 6. Reproducible Training & Evaluation Pipeline Plan

All training runs will be logged to **MLflow** (git commit hash, config YAML, manifest SHA-256, random seed, hyperparameters, metrics, artifacts, and confusion matrices). No model may touch `test_manifest.csv` until hyperparameter tuning, calibration, and OOD thresholds are **frozen on `val_manifest.csv`**.

| Phase | Scope | Stack & Key Design Choices | Exit Gate |
| :--- | :--- | :--- | :--- |
| **Phase 0: Data Audit** *(Next)* | Download DermNet 23-class to `data/raw/dermnet/` (git-ignored). Run `audit_dataset.py --make-splits`. Inspect `conflicts.csv`, `duplicate_clusters.csv`, and IQA distributions. | Python, Pillow, OpenCV (`cv2` Laplacian blur variance), NumPy/Pandas | Team signs off on final 21 classes, post-dedup count ≥10k check, and locked `v1` manifests. |
| **Phase 1: IQA & Enhancement** | Image quality scoring (blur via Laplacian var, exposure/clipping, contrast, resolution) + controlled enhancement ablation (CLAHE on LAB L-channel, optional denoising/white-balance) + train-only augmentations (flip, affine, color jitter, blur/noise simulating phone cameras). | OpenCV, NumPy, PyTorch `torchvision` | Quantify reject-threshold impact on `val`; compare raw vs CLAHE-enhanced inputs. |
| **Phase 2: Classical Baselines** | Extract handcrafted features from IQA-processed images: HSV/LAB color histograms + moments, GLCM texture, LBP, HOG, Gabor/Sobel edge stats, and lesion-region geometry. Train **SVM (RBF)**, **Random Forest**, and **KNN** with `StandardScaler` fit **strictly on train**. | OpenCV, scikit-image, scikit-learn, MLflow | Baseline Macro-F1, Balanced Acc, per-class F1 & confusion matrices logged. |
| **Phase 3: Custom CNN** | Build a clean, modular PyTorch **Custom CNN** (Conv-BN-SiLU/ReLU + residual/SE blocks + GlobalAvgPool + Dropout + 21-logit head) trained from scratch with AdamW, cosine LR, label smoothing / class-weighted loss, mixed precision, and early stopping on `val` Macro-F1. *(Optional secondary reference: pretrained lightweight backbone ablation clearly labeled vs custom CNN.)* | PyTorch, MLflow | Beat classical baselines or document error modes; export frozen penultimate embeddings. |
| **Phase 4: CNN + Handcrafted Fusion** | Concatenate L2-normalized CNN penultimate embeddings + scaled handcrafted features (with optional PCA / projection head). Evaluate **(a) Late/Feature-level Fusion → MLP/Linear head** and **(b) Fusion → SVM / Random Forest** against unimodal models under identical splits. | PyTorch, scikit-learn, NumPy, MLflow | Controlled ablation proving whether fusion improves Macro-F1 / minority-class recall. |
| **Phase 5: Calibration & OOD Rejection** | Fit **Temperature Scaling** (and compare vs Platt/isotonic on validation NLL & ECE). Measure **ECE, MCE, Brier score, reliability diagrams**. Build OOD rejection comparing **Max Softmax Prob (MSP)**, **Energy Score**, and **Mahalanobis distance** in embedding space using non-skin images + held-out excluded/external classes (e.g., Hair Loss / unrelated textures / dermoscopic). Report **AUROC, FPR@95%TPR, and selective-prediction risk–coverage curves**. | PyTorch, scikit-learn, SciPy, MLflow | Frozen temperature `T` and OOD threshold `τ` selected on `val`; final single-shot eval on locked `test`. |
| **Phase 6: Reproducible Packaging** | Save final evaluation report, model card (including limitations, composite-class warnings, non-clinical disclaimer), reproducible Jupyter analysis notebooks, and exported inference contract (`label_map.json`, `thresholds.json`, weights outside Git). | JupyterLab, PyTorch, MLflow | Clean handoff artifact ready for backend/Flutter integration *on their own branch* without touching app code. |

---

## 7. Open Decisions for FYP Team Sign-Off

1. **Final 2 excluded classes:** Confirm dropping `Systemic Disease` + `Hair Loss Photos Alopecia and Other Hair Diseases` (vs dropping `Herpes HPV and Other STDs Photos`).
2. **Dataset acquisition & storage:** Confirm shared local/cloud location for `data/raw/dermnet` (kept outside Git) so everyone runs the exact same archive checksum.
3. **Target image-count floor:** If post-near-duplicate deduplication leaves DermNet-21 around ~16k (above the 10k target), lock single-source DermNet-21 for the primary training corpus and reserve **SCIN / PAD-UFES-20 / DDI / SkinDisNet** strictly for external domain-shift, fairness, and OOD evaluation.
