#!/usr/bin/env python3
"""Feature-level fusion trainer for SkinSight AI (Phase 4).

Combines L2-normalized CNN embeddings + StandardScaler-normalized handcrafted
color/texture/edge descriptors (scaler fit strictly on train split):
  - fusion_mlp: SkinSightFusionNet (PyTorch) with early stopping on val_macro_f1
  - fusion_svm: RBF SVM on fused vectors
  - fusion_rf:  Random Forest on fused vectors

Exports calibration parameters (Temperature Scaling T), OOD thresholds,
confusion matrix, and untouched test-set metrics.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List

import numpy as np  # type: ignore
import torch  # type: ignore
import torch.nn as nn  # type: ignore
from sklearn.ensemble import RandomForestClassifier  # type: ignore
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score  # type: ignore
from sklearn.preprocessing import StandardScaler  # type: ignore
from sklearn.svm import SVC  # type: ignore
from torch.utils.data import DataLoader, TensorDataset  # type: ignore

from skinsight.calibration_ood import calibration_metrics, fit_temperature
from skinsight.models import SkinSightFusionNet
from skinsight.train_cnn import compute_class_weights, seed_everything


def _load_npz(path: Path) -> Dict[str, np.ndarray]:
    data = np.load(path, allow_pickle=False)
    return {k: data[k] for k in data.files}


def run_fusion_training(
    embeddings_dir: Path,
    output_dir: Path,
    class_mapping_path: Path,
    epochs: int = 40,
    batch_size: int = 64,
    lr: float = 5e-4,
    patience: int = 8,
    seed: int = 42,
    mlflow_experiment: str = "skinsight-21class",
) -> Dict[str, object]:
    seed_everything(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    class_meta = json.loads(class_mapping_path.read_text(encoding="utf-8"))
    num_classes = len(class_meta)
    class_names = [str(c["canonical_name"]) for c in class_meta]

    tr = _load_npz(embeddings_dir / "train_features.npz")
    va = _load_npz(embeddings_dir / "val_features.npz")
    te = _load_npz(embeddings_dir / "test_features.npz")

    # Fit StandardScaler STRICTLY on training handcrafted features
    scaler = StandardScaler().fit(tr["handcrafted"])
    hc_tr = scaler.transform(tr["handcrafted"]).astype(np.float32)
    hc_va = scaler.transform(va["handcrafted"]).astype(np.float32)
    hc_te = scaler.transform(te["handcrafted"]).astype(np.float32)

    emb_tr = tr["embeddings"].astype(np.float32)
    emb_va = va["embeddings"].astype(np.float32)
    emb_te = te["embeddings"].astype(np.float32)
    y_tr, y_va, y_te = tr["labels"].astype(np.int64), va["labels"].astype(np.int64), te["labels"].astype(np.int64)

    # 1. PyTorch Fusion MLP
    model = SkinSightFusionNet(
        cnn_emb_dim=emb_tr.shape[1],
        handcrafted_dim=hc_tr.shape[1],
        hidden_dim=256,
        num_classes=num_classes,
        dropout=0.35,
    ).to(device)
    weights = compute_class_weights(y_tr, num_classes).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    dl_tr = DataLoader(TensorDataset(torch.from_numpy(emb_tr), torch.from_numpy(hc_tr), torch.from_numpy(y_tr)), batch_size=batch_size, shuffle=True)

    best_f1, bad, best_ckpt = -1.0, 0, output_dir / "fusion_mlp.pt"
    emb_va_t, hc_va_t = torch.from_numpy(emb_va).to(device), torch.from_numpy(hc_va).to(device)
    emb_te_t, hc_te_t = torch.from_numpy(emb_te).to(device), torch.from_numpy(hc_te).to(device)

    for _epoch in range(epochs):
        model.train()
        for eb, hb, yb in dl_tr:
            eb, hb, yb = eb.to(device), hb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(eb, hb), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            va_logits = model(emb_va_t, hc_va_t).cpu().numpy()
        f1_va = float(f1_score(y_va, va_logits.argmax(axis=1), average="macro"))
        if f1_va > best_f1:
            best_f1 = f1_va
            bad = 0
            torch.save(model.state_dict(), best_ckpt)
        else:
            bad += 1
            if bad >= patience:
                break

    model.load_state_dict(torch.load(best_ckpt, map_location=device))
    model.eval()
    with torch.no_grad():
        va_logits_best = model(emb_va_t, hc_va_t).cpu().numpy()
        te_logits = model(emb_te_t, hc_te_t).cpu().numpy()

    t_opt = fit_temperature(va_logits_best.tolist(), y_va.tolist())
    te_cal = calibration_metrics(te_logits.tolist(), y_te.tolist(), temperature=t_opt)
    te_preds = te_logits.argmax(axis=1)

    results: Dict[str, object] = {
        "fusion_mlp": {
            "val_macro_f1": round(best_f1, 5),
            "test_accuracy": round(float(accuracy_score(y_te, te_preds)), 5),
            "test_balanced_accuracy": round(float(balanced_accuracy_score(y_te, te_preds)), 5),
            "test_macro_f1": round(float(f1_score(y_te, te_preds, average="macro")), 5),
            "temperature_T": t_opt,
            "test_calibration": {k: v for k, v in te_cal.items() if k != "bins"},
        }
    }

    cm = confusion_matrix(y_te, te_preds, labels=list(range(num_classes)))
    with (output_dir / "fusion_mlp_confusion_matrix.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["true\\pred"] + class_names)
        for cname, row in zip(class_names, cm.tolist()):
            w.writerow([cname] + row)

    # 2. Classical heads on fused vectors (SVM-RBF & Random Forest)
    X_tr_fused = np.concatenate([emb_tr, hc_tr], axis=1)
    X_va_fused = np.concatenate([emb_va, hc_va], axis=1)
    X_te_fused = np.concatenate([emb_te, hc_te], axis=1)

    for name, clf in [
        ("fusion_svm_rbf", SVC(C=3.0, kernel="rbf", class_weight="balanced", probability=True, random_state=seed)),
        ("fusion_random_forest", RandomForestClassifier(n_estimators=400, class_weight="balanced_subsample", random_state=seed, n_jobs=-1)),
    ]:
        clf.fit(X_tr_fused, y_tr)
        pv = clf.predict(X_va_fused)
        pt = clf.predict(X_te_fused)
        results[name] = {
            "val_macro_f1": round(float(f1_score(y_va, pv, average="macro")), 5),
            "test_accuracy": round(float(accuracy_score(y_te, pt)), 5),
            "test_balanced_accuracy": round(float(balanced_accuracy_score(y_te, pt)), 5),
            "test_macro_f1": round(float(f1_score(y_te, pt, average="macro")), 5),
        }

    (output_dir / "fusion_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (output_dir / "scaler_params.json").write_text(json.dumps({
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
    }, indent=2), encoding="utf-8")

    try:
        import mlflow  # type: ignore

        mlflow.set_experiment(mlflow_experiment)
        for name, m in results.items():
            with mlflow.start_run(run_name=name):
                mlflow.log_params({"mode": "fusion", "head": name, "seed": seed})
                mlflow.log_metrics({k: float(v) for k, v in m.items() if isinstance(v, (int, float))})
                mlflow.log_artifacts(str(output_dir), artifact_path="fusion_bundle")
    except ImportError:
        pass

    return results
