"""Handcrafted dermatological feature extraction for classical ML & fusion.

Extracts fixed-length, interpretable visual descriptors suitable for SVM,
Random Forest, KNN, and CNN + handcrafted feature fusion:
  - RGB & HSV color channel moments (mean, std, skewness proxy)
  - Normalized HSV color histograms (hue/saturation/value)
  - Grayscale edge strength & directional gradient stats (texture/border proxy)
  - Global/grid luminance variance (local roughness/scale proxy)

Note: Fit any feature scaler (e.g., sklearn StandardScaler) strictly on the
training split to prevent data leakage.
"""

from __future__ import annotations

import math
from typing import List, Tuple

from PIL import Image, ImageFilter, ImageOps, ImageStat

try:
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False


def _norm_hist(hist: List[int], bins: int) -> List[float]:
    """Re-bin a 256-bin histogram to `bins` and L1-normalize."""
    step = 256 // bins
    binned = [float(sum(hist[i * step : (i + 1) * step])) for i in range(bins)]
    total = max(sum(binned), 1.0)
    return [v / total for v in binned]


def _entropy_from_probs(probs: List[float]) -> float:
    return -sum(p * math.log2(p) for p in probs if p > 1e-12)


def extract_handcrafted_features(
    img: Image.Image,
    target_size: Tuple[int, int] = (224, 224),
    color_bins: int = 8,
    grid_size: int = 2,
) -> List[float]:
    """Return a deterministic 1D float feature vector for a single RGB image."""
    resample = Image.Resampling.BILINEAR if hasattr(Image, "Resampling") else Image.BILINEAR
    rgb = ImageOps.exif_transpose(img).convert("RGB").resize(target_size, resample)
    hsv = rgb.convert("HSV")
    gray = rgb.convert("L")

    feats: List[float] = []

    # 1. RGB & HSV channel moments (mean, std) -> 12 features
    rgb_stat = ImageStat.Stat(rgb)
    hsv_stat = ImageStat.Stat(hsv)
    for m, s in zip(rgb_stat.mean, rgb_stat.stddev):
        feats.extend([float(m) / 255.0, float(s) / 255.0])
    for m, s in zip(hsv_stat.mean, hsv_stat.stddev):
        feats.extend([float(m) / 255.0, float(s) / 255.0])

    # 2. Normalized HSV histograms -> 3 * color_bins features (default 24)
    for ch in hsv.split():
        feats.extend(_norm_hist(ch.histogram(), bins=color_bins))

    # 3. Grayscale intensity histogram & Shannon entropy -> color_bins + 1 features (default 9)
    gray_probs = _norm_hist(gray.histogram(), bins=color_bins)
    feats.extend(gray_probs)
    feats.append(_entropy_from_probs(gray_probs) / math.log2(color_bins))

    # 4. Edge / gradient texture statistics
    if HAS_CV2:
        g_arr = np.asarray(gray, dtype=np.float32)
        gx = cv2.Sobel(g_arr, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g_arr, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.sqrt(gx * gx + gy * gy)
        lap = cv2.Laplacian(g_arr, cv2.CV_32F)
        feats.extend([
            float(mag.mean()) / 255.0,
            float(mag.std()) / 255.0,
            float(np.percentile(mag, 90)) / 255.0,
            float(lap.var()) / (255.0 * 255.0),
        ])
    else:
        edges = gray.filter(ImageFilter.FIND_EDGES)
        e_stat = ImageStat.Stat(edges)
        e_probs = _norm_hist(edges.histogram(), bins=color_bins)
        feats.extend([
            float(e_stat.mean[0]) / 255.0,
            float(e_stat.stddev[0]) / 255.0,
            _entropy_from_probs(e_probs) / math.log2(color_bins),
            float(e_stat.var[0]) / (255.0 * 255.0),
        ])

    # 5. Spatial grid luminance mean & std (lesion-vs-border contrast proxy) -> 2 * grid_size^2 (default 8)
    w, h = target_size
    cw, ch_px = w // grid_size, h // grid_size
    for gy_i in range(grid_size):
        for gx_i in range(grid_size):
            tile = gray.crop((gx_i * cw, gy_i * ch_px, (gx_i + 1) * cw, (gy_i + 1) * ch_px))
            t_stat = ImageStat.Stat(tile)
            feats.extend([float(t_stat.mean[0]) / 255.0, float(t_stat.stddev[0]) / 255.0])

    return feats


def get_feature_names(color_bins: int = 8, grid_size: int = 2) -> List[str]:
    """Return human-readable names matching `extract_handcrafted_features` order."""
    names: List[str] = []
    for space in ("rgb", "hsv"):
        for c in space:
            names.extend([f"{space}_{c}_mean", f"{space}_{c}_std"])
    for c in ("h", "s", "v"):
        for b in range(color_bins):
            names.append(f"hsv_{c}_hist_{b}")
    for b in range(color_bins):
        names.append(f"gray_hist_{b}")
    names.append("gray_entropy")
    names.extend(["edge_mean_or_mag", "edge_std_or_mag_std", "edge_entropy_or_p90", "laplacian_or_edge_var"])
    for gy_i in range(grid_size):
        for gx_i in range(grid_size):
            names.extend([f"grid_{gy_i}_{gx_i}_mean", f"grid_{gy_i}_{gx_i}_std"])
    return names
