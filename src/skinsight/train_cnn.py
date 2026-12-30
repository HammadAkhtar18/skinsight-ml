#!/usr/bin/env python3
"""Complete PyTorch CNN trainer for SkinSight AI (Kaggle / Colab / Local GPU).

Supports both:
  - custom_cnn:  SkinSightCustomCNN trained from scratch (residual + SE blocks)
  - mobilenetv2: Pretrained MobileNetV2 transfer learning with freeze warm-up
                 and full fine-tuning + 256-d embedding projection head

Features:
  - Deterministic seeding (random, numpy, torch, cudnn)
  - Reads strictly from verified leakage-free CSV manifests
  - Canonical 21-class label resolution via YAML config
  - Optional LAB-space CLAHE enhancement ablation (--enhance-clahe)
  - Train-only realistic smartphone augmentations
  - Class-weighted CrossEntropyLoss with label smoothing
  - AdamW + linear warmup + CosineAnnealingLR + AMP mixed precision + grad clip
  - Early stopping & best checkpoint strictly on val_macro_f1
  - Validation Temperature Scaling (T) & MSP/Energy OOD thresholds (tau)
  - Single-shot untouched test evaluation (per-class P/R/F1, ROC-AUC, ECE/MCE,
    Brier, NLL, confusion matrix, CPU/GPU inference latency)
  - Exports train/val/test embeddings + handcrafted features (.npz) for Phase 4
  - Exports complete FastAPI-ready artifact bundle
  - Full MLflow logging (if mlflow is installed)
"""

from __future__ import annotations

import csv
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np  # type: ignore
import torch  # type: ignore
import torch.nn as nn  # type: ignore
import torch.nn.functional as F  # type: ignore
from PIL import Image, ImageOps
from sklearn.metrics import (  # type: ignore
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset  # type: ignore
from torchvision import models as tv_models  # type: ignore
from torchvision import transforms  # type: ignore

from skinsight.calibration_ood import (
    calibration_metrics,
    energy_id_score,
    fit_temperature,
    msp_id_score,
    selective_risk_coverage,
)
from skinsight.features import extract_handcrafted_features
from skinsight.iqa import enhance_image
from skinsight.models import SkinSightCustomCNN


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class SkinSightMobileNetV2(nn.Module):
    """Pretrained MobileNetV2 with exposed 256-d embedding projection head."""

    def __init__(self, num_classes: int = 21, embedding_dim: int = 256, dropout: float = 0.3, pretrained: bool = True) -> None:
        super().__init__()
        weights = tv_models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        base = tv_models.mobilenet_v2(weights=weights)
        self.features = base.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Sequential(
            nn.Linear(base.last_channel, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.SiLU(inplace=True),
        )
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def freeze_backbone(self, freeze: bool = True) -> None:
        for p in self.features.parameters():
            p.requires_grad = not freeze

    def extract_embedding(self, x: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        h = self.features(x)
        h = self.pool(h).flatten(1)
        emb = self.proj(h)
        return F.normalize(emb, dim=1) if normalize else emb

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.extract_embedding(x, normalize=False)
        return self.classifier(self.drop(emb))


class ManifestImageDataset(Dataset):
    """PyTorch Dataset backed strictly by an audited SkinSight CSV manifest."""

    def __init__(
        self,
        manifest_csv: Path,
        data_dir: Path,
        raw_to_id: Dict[str, int],
        transform: transforms.Compose,
        enhance_clahe: bool = False,
        return_handcrafted: bool = False,
    ) -> None:
        self.data_dir = data_dir
        self.transform = transform
        self.enhance_clahe = enhance_clahe
        self.return_handcrafted = return_handcrafted
        self.items: List[Tuple[str, int, str]] = []

        with manifest_csv.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                raw_lc = row["raw_label"].strip().lower()
                if raw_lc not in raw_to_id:
                    continue
                self.items.append((row["rel_path"], raw_to_id[raw_lc], row["image_id"]))

        if not self.items:
            raise ValueError(f"No valid items matched class map in {manifest_csv}")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        rel_path, label, image_id = self.items[idx]
        with Image.open(self.data_dir / rel_path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            if self.enhance_clahe:
                im = enhance_image(im)
            tensor = self.transform(im)
            if self.return_handcrafted:
                hc = torch.tensor(extract_handcrafted_features(im), dtype=torch.float32)
                return tensor, label, image_id, hc
            return tensor, label, image_id


def build_label_lookup(manifest_csv: Path, label_map_path: Optional[Path] = None) -> Tuple[Dict[str, int], List[Dict[str, object]]]:
    """Build deterministic raw_label (lowercase) -> class_id mapping."""
    if label_map_path and label_map_path.is_file():
        try:
            import yaml  # type: ignore

            cfg = yaml.safe_load(label_map_path.read_text(encoding="utf-8"))
            raw_to_id: Dict[str, int] = {}
            class_meta: List[Dict[str, object]] = []
            for entry in cfg.get("canonical_classes", []):
                cid = int(entry["id"])
                raw_to_id[entry["dermnet_raw_label"].strip().lower()] = cid
                class_meta.append({
                    "id": cid,
                    "canonical_name": entry["canonical_name"],
                    "display_name": entry["display_name"],
                    "dermnet_raw_label": entry["dermnet_raw_label"],
                    "is_composite": bool(entry.get("is_composite", False)),
                    "risk_tier": entry.get("risk_tier", "routine"),
                })
            # Verify manifest labels exist; fall back gracefully if a custom mirror slightly renames folders
            with manifest_csv.open("r", encoding="utf-8") as f:
                manifest_labels = {r["raw_label"].strip().lower() for r in csv.DictReader(f)}
            matched = manifest_labels & set(raw_to_id.keys())
            if len(matched) == len(raw_to_id):
                return raw_to_id, class_meta
            print(
                f"[WARN] Label map matched {len(matched)}/{len(raw_to_id)} manifest labels. "
                "Using sorted manifest labels fallback — verify folder names!",
            )
        except ImportError:
            pass

    with manifest_csv.open("r", encoding="utf-8") as f:
        labels = sorted({r["raw_label"].strip() for r in csv.DictReader(f)})
    raw_to_id = {lbl.lower(): idx for idx, lbl in enumerate(labels)}
    class_meta = [
        {"id": idx, "canonical_name": lbl.lower().replace(" ", "_"), "display_name": lbl, "dermnet_raw_label": lbl}
        for idx, lbl in enumerate(labels)
    ]
    return raw_to_id, class_meta


def build_transforms(image_size: int = 224) -> Tuple[transforms.Compose, transforms.Compose]:
    imagenet_mean = (0.485, 0.456, 0.406)
    imagenet_std = (0.229, 0.224, 0.225)
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(0.80, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=20),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(int(round(image_size * 256 / 224))),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
    ])
    return train_tf, eval_tf


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    extract_features: bool = False,
) -> Dict[str, object]:
    model.eval()
    all_logits: List[np.ndarray] = []
    all_labels: List[int] = []
    all_ids: List[str] = []
    all_embs: List[np.ndarray] = []
    all_hc: List[np.ndarray] = []
    latencies_ms: List[float] = []

    for batch in loader:
        if len(batch) == 4:
            x, y, img_ids, hc = batch
        else:
            x, y, img_ids = batch
            hc = None
        x = x.to(device, non_blocking=True)
        t0 = time.perf_counter()
        logits = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms / max(x.size(0), 1))

        all_logits.append(logits.cpu().numpy())
        all_labels.extend(y.numpy().tolist())
        all_ids.extend(list(img_ids))

        if extract_features:
            emb = model.extract_embedding(x, normalize=True)  # type: ignore[attr-defined]
            all_embs.append(emb.cpu().numpy())
            if hc is not None:
                all_hc.append(hc.numpy())

    logits_np = np.concatenate(all_logits, axis=0)
    labels_np = np.asarray(all_labels, dtype=np.int64)
    preds_np = logits_np.argmax(axis=1)

    out: Dict[str, object] = {
        "logits": logits_np,
        "labels": labels_np,
        "preds": preds_np,
        "image_ids": all_ids,
        "accuracy": float(accuracy_score(labels_np, preds_np)),
        "balanced_accuracy": float(balanced_accuracy_score(labels_np, preds_np)),
        "macro_f1": float(f1_score(labels_np, preds_np, average="macro")),
        "weighted_f1": float(f1_score(labels_np, preds_np, average="weighted")),
        "mean_latency_ms": float(np.mean(latencies_ms)) if latencies_ms else 0.0,
        "p95_latency_ms": float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0,
    }
    if extract_features and all_embs:
        out["embeddings"] = np.concatenate(all_embs, axis=0)
    if extract_features and all_hc:
        out["handcrafted"] = np.concatenate(all_hc, axis=0)
    return out


def compute_class_weights(labels: Sequence[int], num_classes: int) -> torch.Tensor:
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (num_classes * counts)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def run_cnn_training(
    arch: str,
    manifests_dir: Path,
    data_dir: Path,
    output_dir: Path,
    gate_info: Dict[str, object],
    label_map_path: Optional[Path] = None,
    enhance_clahe: bool = False,
    epochs: int = 40,
    batch_size: int = 32,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    label_smoothing: float = 0.05,
    freeze_epochs: int = 5,
    patience: int = 8,
    num_workers: int = 2,
    seed: int = 42,
    mlflow_experiment: str = "skinsight-21class",
    export_embeddings: bool = True,
) -> Dict[str, object]:
    """Train, calibrate, threshold, evaluate on untouched test, and export full artifact bundle."""
    seed_everything(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    raw_to_id, class_meta = build_label_lookup(manifests_dir / "train_manifest.csv", label_map_path)
    num_classes = len(class_meta)
    class_names = [str(c["canonical_name"]) for c in class_meta]

    train_tf, eval_tf = build_transforms(224)
    ds_train = ManifestImageDataset(manifests_dir / "train_manifest.csv", data_dir, raw_to_id, train_tf, enhance_clahe)
    ds_val = ManifestImageDataset(manifests_dir / "val_manifest.csv", data_dir, raw_to_id, eval_tf, enhance_clahe)
    ds_test = ManifestImageDataset(manifests_dir / "test_manifest.csv", data_dir, raw_to_id, eval_tf, enhance_clahe)

    dl_train = DataLoader(ds_train, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=use_amp, drop_last=False)
    dl_val = DataLoader(ds_val, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=use_amp)
    dl_test = DataLoader(ds_test, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=use_amp)

    if arch == "custom_cnn":
        model: nn.Module = SkinSightCustomCNN(num_classes=num_classes, embedding_dim=256, dropout=0.30, use_se=True)
    elif arch == "mobilenetv2":
        model = SkinSightMobileNetV2(num_classes=num_classes, embedding_dim=256, dropout=0.30, pretrained=True)
        model.freeze_backbone(True)
    else:
        raise ValueError(f"Unsupported arch: {arch}")
    model.to(device)

    class_weights = compute_class_weights([y for _, y, _ in ds_train.items], num_classes).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    def lr_lambda(epoch: int) -> float:
        warmup = min(3, max(1, epochs // 10))
        if epoch < warmup:
            return float(epoch + 1) / float(warmup)
        progress = float(epoch - warmup) / float(max(1, epochs - warmup))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_f1 = -1.0
    best_epoch = -1
    bad_epochs = 0
    best_ckpt = output_dir / "model.pt"
    history: List[Dict[str, float]] = []

    try:
        import mlflow  # type: ignore

        mlflow.set_experiment(mlflow_experiment)
        run_ctx = mlflow.start_run(run_name=f"{arch}_clahe{int(enhance_clahe)}_s{seed}")
        has_mlflow = True
    except ImportError:
        from contextlib import nullcontext

        run_ctx = nullcontext()
        has_mlflow = False

    with run_ctx:
        if has_mlflow:
            mlflow.log_params({
                "arch": arch,
                "num_classes": num_classes,
                "enhance_clahe": enhance_clahe,
                "epochs": epochs,
                "batch_size": batch_size,
                "lr": lr,
                "weight_decay": weight_decay,
                "label_smoothing": label_smoothing,
                "seed": seed,
                "device": str(device),
                "train_count": len(ds_train),
                "val_count": len(ds_val),
                "test_count": len(ds_test),
                "git_commit": gate_info.get("git_commit", "unknown"),
            })

        for epoch in range(epochs):
            if arch == "mobilenetv2" and epoch == freeze_epochs:
                model.freeze_backbone(False)  # type: ignore[attr-defined]
                for g in optimizer.param_groups:
                    g["lr"] = lr * 0.3

            model.train()
            running_loss = 0.0
            for batch in dl_train:
                x, y = batch[0].to(device, non_blocking=True), batch[1].to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(x)
                    loss = criterion(logits, y)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                scaler.step(optimizer)
                scaler.update()
                running_loss += float(loss.item()) * x.size(0)

            scheduler.step()
            train_loss = running_loss / max(len(ds_train), 1)
            val_res = evaluate_loader(model, dl_val, device)
            val_f1 = float(val_res["macro_f1"])
            val_acc = float(val_res["accuracy"])
            val_bal = float(val_res["balanced_accuracy"])

            row = {
                "epoch": epoch + 1,
                "train_loss": round(train_loss, 5),
                "val_accuracy": round(val_acc, 5),
                "val_balanced_accuracy": round(val_bal, 5),
                "val_macro_f1": round(val_f1, 5),
                "lr": round(optimizer.param_groups[0]["lr"], 7),
            }
            history.append(row)
            print(json.dumps(row))
            if has_mlflow:
                mlflow.log_metrics({k: v for k, v in row.items() if k != "epoch"}, step=epoch + 1)

            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_epoch = epoch + 1
                bad_epochs = 0
                torch.save(model.state_dict(), best_ckpt)
            else:
                bad_epochs += 1
                if bad_epochs >= patience:
                    print(f"[INFO] Early stopping at epoch {epoch + 1} (best epoch={best_epoch}, val_macro_f1={best_val_f1:.4f})")
                    break

        # Reload best checkpoint strictly selected by val_macro_f1
        model.load_state_dict(torch.load(best_ckpt, map_location=device))
        val_best = evaluate_loader(model, dl_val, device)

        # Fit calibration temperature T and OOD thresholds strictly on validation set
        val_logits_list = val_best["logits"].tolist()
        val_labels_list = val_best["labels"].tolist()
        t_opt = fit_temperature(val_logits_list, val_labels_list)
        val_cal_pre = calibration_metrics(val_logits_list, val_labels_list, temperature=1.0)
        val_cal_post = calibration_metrics(val_logits_list, val_labels_list, temperature=t_opt)
        val_msp_scores = [msp_id_score(lg, temperature=t_opt) for lg in val_logits_list]
        val_energy_scores = [energy_id_score(lg, temperature=t_opt) for lg in val_logits_list]
        msp_tau_95 = float(np.percentile(val_msp_scores, 5))
        energy_tau_95 = float(np.percentile(val_energy_scores, 5))

        # Single-shot UNTOUCHED test set evaluation
        test_res = evaluate_loader(model, dl_test, device)
        test_logits_list = test_res["logits"].tolist()
        test_labels_np = test_res["labels"]
        test_preds_np = test_res["preds"]
        test_probs_cal = np.asarray([torch.softmax(torch.tensor(lg) / t_opt, dim=0).numpy() for lg in test_logits_list])
        test_cal = calibration_metrics(test_logits_list, test_labels_np.tolist(), temperature=t_opt)
        test_confs = test_probs_cal.max(axis=1).tolist()
        test_correct = (test_preds_np == test_labels_np).astype(int).tolist()
        risk_cov = selective_risk_coverage(test_confs, test_correct)

        try:
            test_roc_auc = float(roc_auc_score(test_labels_np, test_probs_cal, multi_class="ovr", average="macro"))
        except ValueError:
            test_roc_auc = None

        cm = confusion_matrix(test_labels_np, test_preds_np, labels=list(range(num_classes)))
        report = classification_report(
            test_labels_np, test_preds_np, labels=list(range(num_classes)),
            target_names=class_names, output_dict=True, zero_division=0,
        )

        # Save FastAPI-ready artifact bundle
        (output_dir / "class_mapping.json").write_text(json.dumps(class_meta, indent=2), encoding="utf-8")
        (output_dir / "preprocessing_config.json").write_text(json.dumps({
            "image_size": [224, 224],
            "color_space": "RGB",
            "normalize_mean": [0.485, 0.456, 0.406],
            "normalize_std": [0.229, 0.224, 0.225],
            "enhance_clahe": enhance_clahe,
        }, indent=2), encoding="utf-8")
        (output_dir / "calibration_thresholds.json").write_text(json.dumps({
            "method": "temperature_scaling",
            "temperature": t_opt,
            "msp_ood_threshold_95tpr": round(msp_tau_95, 5),
            "energy_ood_threshold_95tpr": round(energy_tau_95, 5),
            "val_calibration_pre": {k: v for k, v in val_cal_pre.items() if k != "bins"},
            "val_calibration_post": {k: v for k, v in val_cal_post.items() if k != "bins"},
        }, indent=2), encoding="utf-8")
        (output_dir / "dataset_manifest_sha256.json").write_text(
            json.dumps(gate_info.get("manifest_sha256", {}), indent=2), encoding="utf-8"
        )
        (output_dir / "random_seed.txt").write_text(f"{seed}\n", encoding="utf-8")

        final_metrics = {
            "arch": arch,
            "best_epoch": best_epoch,
            "val_macro_f1": round(best_val_f1, 5),
            "test_accuracy": round(float(test_res["accuracy"]), 5),
            "test_balanced_accuracy": round(float(test_res["balanced_accuracy"]), 5),
            "test_macro_f1": round(float(test_res["macro_f1"]), 5),
            "test_weighted_f1": round(float(test_res["weighted_f1"]), 5),
            "test_macro_roc_auc_ovr": round(test_roc_auc, 5) if test_roc_auc is not None else None,
            "test_calibration": {k: v for k, v in test_cal.items() if k != "bins"},
            "test_selective_risk_coverage": risk_cov,
            "test_mean_latency_ms": round(float(test_res["mean_latency_ms"]), 3),
            "test_p95_latency_ms": round(float(test_res["p95_latency_ms"]), 3),
            "per_class_report": report,
        }
        (output_dir / "metrics.json").write_text(json.dumps(final_metrics, indent=2), encoding="utf-8")
        (output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

        with (output_dir / "confusion_matrix.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["true\\pred"] + class_names)
            for cname, row_vals in zip(class_names, cm.tolist()):
                writer.writerow([cname] + row_vals)

        if export_embeddings:
            emb_dir = output_dir / "embeddings"
            emb_dir.mkdir(exist_ok=True)
            for split_name in ("train", "val", "test"):
                ds_emb = ManifestImageDataset(
                    manifests_dir / f"{split_name}_manifest.csv",
                    data_dir, raw_to_id, eval_tf,
                    enhance_clahe=enhance_clahe, return_handcrafted=True,
                )
                dl_emb = DataLoader(ds_emb, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=use_amp)
                e_res = evaluate_loader(model, dl_emb, device, extract_features=True)
                np.savez_compressed(
                    emb_dir / f"{split_name}_features.npz",
                    embeddings=e_res["embeddings"],
                    handcrafted=e_res["handcrafted"],
                    labels=e_res["labels"],
                    image_ids=np.asarray(e_res["image_ids"]),
                )

        if has_mlflow:
            mlflow.log_metrics({
                "best_epoch": best_epoch,
                "best_val_macro_f1": best_val_f1,
                "test_accuracy": final_metrics["test_accuracy"],
                "test_balanced_accuracy": final_metrics["test_balanced_accuracy"],
                "test_macro_f1": final_metrics["test_macro_f1"],
                "test_ece": test_cal["ece"],
                "test_nll": test_cal["nll"],
                "test_brier": test_cal["brier"],
                "temperature_T": t_opt,
            })
            mlflow.log_artifacts(str(output_dir), artifact_path="bundle")

    return final_metrics
