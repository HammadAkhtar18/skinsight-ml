"""Image Quality Assessment (IQA) and controlled enhancement for SkinSight AI.

Uses OpenCV (LAB-space CLAHE, Laplacian variance, optional bilateral denoising)
when installed, with a clean pure-Pillow fallback so audits and smoke tests run
even in lightweight environments.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

from PIL import Image, ImageFilter, ImageOps, ImageStat

try:
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False


@dataclass
class IQAConfig:
    min_width: int = 128
    min_height: int = 128
    max_aspect_ratio: float = 3.0
    # Blur thresholds differ between OpenCV Laplacian variance and Pillow edge var
    min_sharpness_cv2: float = 35.0
    min_sharpness_pil: float = 200.0
    min_luminance: float = 35.0
    max_luminance: float = 225.0
    min_contrast_std: float = 18.0
    max_dark_clip_ratio: float = 0.45
    max_bright_clip_ratio: float = 0.45
    # Enhancement parameters (LAB-space CLAHE when cv2 available)
    clahe_clip_limit: float = 2.0
    clahe_tile_grid: Tuple[int, int] = (8, 8)
    denoise: bool = False


@dataclass
class IQAResult:
    decision: str  # "PASS", "ENHANCE", or "REJECT"
    width: int
    height: int
    aspect_ratio: float
    sharpness_score: float
    sharpness_method: str
    mean_luminance: float
    std_contrast: float
    dark_clip_ratio: float
    bright_clip_ratio: float
    reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def assess_image_quality(img: Image.Image, cfg: Optional[IQAConfig] = None) -> IQAResult:
    """Assess clinical/smartphone image suitability before screening inference."""
    cfg = cfg or IQAConfig()
    rgb = ImageOps.exif_transpose(img).convert("RGB")
    width, height = rgb.size
    aspect = width / max(height, 1)
    gray = rgb.convert("L")

    stat = ImageStat.Stat(gray)
    mean_lum = float(stat.mean[0])
    std_con = float(stat.stddev[0])
    hist = gray.histogram()
    total_px = max(sum(hist), 1)
    dark_clip = float(sum(hist[:6])) / total_px
    bright_clip = float(sum(hist[250:])) / total_px

    if HAS_CV2:
        arr = np.asarray(gray, dtype=np.uint8)
        sharpness = float(cv2.Laplacian(arr, cv2.CV_64F).var())
        method = "cv2_laplacian_var"
        min_sharp = cfg.min_sharpness_cv2
    else:
        edges = gray.filter(ImageFilter.FIND_EDGES)
        sharpness = float(ImageStat.Stat(edges).var[0])
        method = "pil_find_edges_var"
        min_sharp = cfg.min_sharpness_pil

    reject_reasons: List[str] = []
    enhance_reasons: List[str] = []

    if width < cfg.min_width or height < cfg.min_height:
        reject_reasons.append(f"low_resolution({width}x{height})")
    if aspect > cfg.max_aspect_ratio or (1.0 / max(aspect, 1e-6)) > cfg.max_aspect_ratio:
        reject_reasons.append(f"extreme_aspect_ratio({aspect:.2f})")
    if sharpness < min_sharp:
        reject_reasons.append(f"blurry({sharpness:.1f}<{min_sharp:.1f})")
    if dark_clip > cfg.max_dark_clip_ratio:
        reject_reasons.append(f"severe_underexposure_clip({dark_clip:.2f})")
    if bright_clip > cfg.max_bright_clip_ratio:
        reject_reasons.append(f"severe_overexposure_clip({bright_clip:.2f})")

    if not reject_reasons:
        if mean_lum < cfg.min_luminance:
            enhance_reasons.append(f"dark_image(lum={mean_lum:.1f})")
        elif mean_lum > cfg.max_luminance:
            enhance_reasons.append(f"bright_image(lum={mean_lum:.1f})")
        if std_con < cfg.min_contrast_std:
            enhance_reasons.append(f"low_contrast(std={std_con:.1f})")

    if reject_reasons:
        decision = "REJECT"
        reasons = reject_reasons
    elif enhance_reasons:
        decision = "ENHANCE"
        reasons = enhance_reasons
    else:
        decision = "PASS"
        reasons = []

    return IQAResult(
        decision=decision,
        width=width,
        height=height,
        aspect_ratio=round(aspect, 4),
        sharpness_score=round(sharpness, 3),
        sharpness_method=method,
        mean_luminance=round(mean_lum, 3),
        std_contrast=round(std_con, 3),
        dark_clip_ratio=round(dark_clip, 5),
        bright_clip_ratio=round(bright_clip, 5),
        reasons=reasons,
    )


def enhance_image(img: Image.Image, cfg: Optional[IQAConfig] = None) -> Image.Image:
    """Apply controlled contrast/illumination enhancement (CLAHE on LAB L-channel)."""
    cfg = cfg or IQAConfig()
    rgb = ImageOps.exif_transpose(img).convert("RGB")
    if HAS_CV2:
        arr = np.asarray(rgb, dtype=np.uint8)
        if cfg.denoise:
            arr = cv2.bilateralFilter(arr, d=5, sigmaColor=35, sigmaSpace=35)
        lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(
            clipLimit=cfg.clahe_clip_limit, tileGridSize=cfg.clahe_tile_grid
        )
        l_eq = clahe.apply(l_ch)
        merged = cv2.merge((l_eq, a_ch, b_ch))
        out = cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)
        return Image.fromarray(out, mode="RGB")

    # Pure-Pillow fallback: gentle per-channel autocontrast preserving color balance
    return ImageOps.autocontrast(rgb, cutoff=1)
