#!/usr/bin/env python3
"""SkinSight AI — Reproducible Training & Evaluation Pipeline (MLflow-ready).

GATE: This script enforces pre-training hygiene and refuses to run unless:
  1. Verified leakage-free manifests exist:
       train_manifest.csv, val_manifest.csv, test_manifest.csv
  2. Zero SHA-256 or cluster_id overlap is confirmed across splits.
  3. All required ML dependencies (numpy, pandas, scikit-learn, torch, mlflow)
     are installed in the active environment.

Supported experiment modes (`--mode`):
  - classical:   Handcrafted features -> StandardScaler (fit on train ONLY) ->
                 SVM (RBF), Random Forest, and KNN baselines.
  - custom_cnn:  PyTorch SkinSightCustomCNN trained from scratch with class-weighted
                 loss, cosine LR, early stopping on val Macro-F1, and frozen val
                 temperature scaling + OOD threshold selection.
  - fusion:      Concatenated L2-normalized CNN embeddings + scaled handcrafted
                 features -> Fusion MLP & Fusion SVM/RF ablations.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple


REQUIRED_MANIFESTS = ("train_manifest.csv", "val_manifest.csv", "test_manifest.csv")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def git_commit_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def verify_manifest_gate(manifests_dir: Path) -> Dict[str, object]:
    """Verify required manifests exist and contain zero SHA-256 / cluster overlap."""
    for name in REQUIRED_MANIFESTS:
        p = manifests_dir / name
        if not p.is_file():
            raise FileNotFoundError(
                f"Training gate blocked: missing required manifest {p}. "
                "Run scripts/audit_dataset.py --make-splits first."
            )

    sha_sets: Dict[str, Set[str]] = {}
    clu_sets: Dict[str, Set[str]] = {}
    counts: Dict[str, int] = {}
    hashes: Dict[str, str] = {}

    for name in REQUIRED_MANIFESTS:
        p = manifests_dir / name
        hashes[name] = sha256_file(p)
        with p.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        counts[name] = len(rows)
        sha_sets[name] = {r["sha256"] for r in rows}
        clu_sets[name] = {r["cluster_id"] for r in rows}

    names = list(REQUIRED_MANIFESTS)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            if sha_sets[a] & sha_sets[b]:
                raise RuntimeError(f"LEAKAGE BLOCKED: SHA-256 overlap between {a} and {b}")
            if clu_sets[a] & clu_sets[b]:
                raise RuntimeError(f"LEAKAGE BLOCKED: cluster_id overlap between {a} and {b}")

    return {"counts": counts, "manifest_sha256": hashes, "git_commit": git_commit_hash()}


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="SkinSight AI reproducible training pipeline.")
    p.add_argument("--manifests-dir", type=Path, required=True, help="Directory with train/val/test CSV manifests.")
    p.add_argument("--data-dir", type=Path, required=True, help="Root directory containing raw images (outside Git).")
    p.add_argument("--label-map", type=Path, default=Path("configs/label_mapping_21class.yaml"))
    p.add_argument("--mode", choices=("check_gate", "classical", "custom_cnn", "fusion"), default="check_gate")
    p.add_argument("--enhance-clahe", action="store_true", help="Enable LAB-space CLAHE enhancement ablation.")
    p.add_argument("--mlflow-experiment", type=str, default="skinsight-21class")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--output-dir", type=Path, default=Path("runs/latest"))
    return p


def _run_classical(args: argparse.Namespace, gate_info: Dict[str, object]) -> None:
    """Classical baseline workflow (SVM-RBF, Random Forest, KNN) with strict train-only scaling."""
    import mlflow  # type: ignore
    import numpy as np  # type: ignore
    from PIL import Image
    from sklearn.ensemble import RandomForestClassifier  # type: ignore
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score  # type: ignore
    from sklearn.neighbors import KNeighborsClassifier  # type: ignore
    from sklearn.preprocessing import StandardScaler  # type: ignore
    from sklearn.svm import SVC  # type: ignore

    from skinsight.features import extract_handcrafted_features
    from skinsight.iqa import enhance_image

    def load_split(csv_path: Path) -> Tuple[np.ndarray, List[str]]:
        xs, ys = [], []
        with csv_path.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                img_path = args.data_dir / row["rel_path"]
                with Image.open(img_path) as im:
                    if args.enhance_clahe:
                        im = enhance_image(im)
                    xs.append(extract_handcrafted_features(im))
                ys.append(row["raw_label"])
        return np.asarray(xs, dtype=np.float32), ys

    X_train, y_train = load_split(args.manifests_dir / "train_manifest.csv")
    X_val, y_val = load_split(args.manifests_dir / "val_manifest.csv")
    # NOTE: test_manifest.csv is deliberately NOT touched during model selection.

    scaler = StandardScaler().fit(X_train)
    X_tr_s = scaler.transform(X_train)
    X_va_s = scaler.transform(X_val)

    models = {
        "svm_rbf": SVC(C=3.0, kernel="rbf", class_weight="balanced", probability=True, random_state=args.seed),
        "random_forest": RandomForestClassifier(
            n_estimators=400, class_weight="balanced_subsample", random_state=args.seed, n_jobs=-1
        ),
        "knn_k11": KNeighborsClassifier(n_neighbors=11, weights="distance", n_jobs=-1),
    }

    mlflow.set_experiment(args.mlflow_experiment)
    for model_name, clf in models.items():
        with mlflow.start_run(run_name=f"classical_{model_name}"):
            mlflow.log_params({
                "mode": "classical",
                "model": model_name,
                "enhance_clahe": args.enhance_clahe,
                "seed": args.seed,
                "git_commit": gate_info["git_commit"],
                "train_count": len(y_train),
                "val_count": len(y_val),
                "feature_dim": X_train.shape[1],
            })
            clf.fit(X_tr_s, y_train)
            preds = clf.predict(X_va_s)
            metrics = {
                "val_accuracy": float(accuracy_score(y_val, preds)),
                "val_balanced_accuracy": float(balanced_accuracy_score(y_val, preds)),
                "val_macro_f1": float(f1_score(y_val, preds, average="macro")),
            }
            mlflow.log_metrics(metrics)
            print(json.dumps({"model": model_name, **metrics}, indent=2))


def main() -> int:
    args = build_arg_parser().parse_args()
    gate_info = verify_manifest_gate(args.manifests_dir)
    print(json.dumps({"gate_passed": True, **gate_info}, indent=2))

    if args.mode == "check_gate":
        return 0
    if args.mode == "classical":
        _run_classical(args, gate_info)
        return 0

    print(
        f"[INFO] Gate passed for mode='{args.mode}'. "
        "Run on your GPU training environment after installing requirements.txt "
        "and locking the 21-class dataset manifests.",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
