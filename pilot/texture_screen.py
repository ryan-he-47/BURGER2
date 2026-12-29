"""Pattern-agnostic local texture diagnostic for scanned drawable surfaces."""

import numpy as np
from scipy import ndimage

STROKE_SCALE_MM = 1.0
SMOOTH_SIGMA_MM = 0.25  # 4 * sigma = 1.0 mm nominal stroke scale
LOW_CONTRAST_TH = 0.25  # normalized CIE L* contrast (25 L* units)
EDGE_GRAD_TH = 0.18  # normalized CIE L* gradient (18 L* units / mm)
RETAIN_LIMITS = (0.35, 0.05, 0.06)  # min contrast_p10, max low_contrast, max edge
NEUTRAL_LIMITS = (0.20, 0.20, 0.25)  # max contrast_p10, min low_contrast, min edge


def _srgb_to_lightness(rgb):
    """Convert sRGB values in [0, 255] to normalized CIE L* in [0, 1]."""
    c = np.asarray(rgb, dtype=np.float64) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    y = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
    d = 6.0 / 29.0
    f = np.where(y > d**3, np.cbrt(y), y / (3.0 * d**2) + 4.0 / 29.0)
    return 1.16 * f - 0.16


def evaluate_texture(rgb, valid, *, mm_per_px, ink_rgb=(10, 32, 92)):
    """Diagnose local surface texture difficulty at ~1 mm stroke scale.

    Evaluates an orthographically sampled drawable patch without looking at the
    target pattern and without editing the image.

    Args:
        rgb: (H, W, 3) uint8 sRGB patch from a real scanned asset.
        valid: (H, W) bool drawable-region mask. Invalid pixels get zero weight
            in smoothing and are excluded from 3x3 gradient stencils.
        mm_per_px: Orthographic pixel spacing in millimeters per pixel (> 0).
        ink_rgb: Reference ink color as 3 sRGB values in [0, 255].

    Returns:
        Flat JSON-safe dict with contrast_p10 and contrast_median (normalized
        CIE L* contrast |L_smooth - L_ink| in [0, 1] at 4*sigma = 1.0 mm),
        low_contrast_fraction (valid pixels with contrast < 0.25),
        edge_fraction (3x3-interior valid pixels with |grad L_smooth| >= 0.18
        L*/100 per mm), edge_p90 (L*/100 per mm), valid_pixels, scale_mm, and
        recommendation in {"retain", "attenuate", "neutral"}.

    Rules (project rendering-difficulty heuristics only):
        - "neutral": contrast_p10 < 0.20, low_contrast_fraction >= 0.20, or
          edge_fraction >= 0.25 (dark/ink-colored or heavily cluttered surfaces).
        - "retain": contrast_p10 >= 0.35, low_contrast_fraction <= 0.05, and
          edge_fraction <= 0.06 (clean, high-contrast surfaces).
        - "attenuate": intermediate contrast or local clutter.

    Limitations:
        Luminance-only (ignores isoluminant chroma clutter, specular glare,
        foreshortening, and wrist occlusion from policy views). Thresholds are
        heuristic rendering controls, not universal visibility standards.
        Under-samples ~1 mm texture when mm_per_px > 0.5; returns
        edge_fraction = 0.0 if valid has no 3x3 interior pixel.
    """
    rgb_arr, valid_arr = np.asarray(rgb), np.asarray(valid)
    if rgb_arr.ndim != 3 or rgb_arr.shape[2] != 3 or rgb_arr.dtype != np.uint8:
        raise ValueError("rgb must be an HxWx3 uint8 sRGB array")
    if valid_arr.shape != rgb_arr.shape[:2] or valid_arr.dtype != np.bool_:
        raise ValueError("valid must be an HxW bool mask matching rgb")
    mm_per_px = float(mm_per_px)
    if not np.isfinite(mm_per_px) or mm_per_px <= 0.0:
        raise ValueError("mm_per_px must be a finite positive number")
    ink = np.asarray(ink_rgb, dtype=np.float64)
    if ink.shape != (3,) or not np.all(np.isfinite(ink)) or np.any((ink < 0.0) | (ink > 255.0)):
        raise ValueError("ink_rgb must contain 3 finite values in [0, 255]")
    if not np.any(valid_arr):
        raise ValueError("valid mask must contain at least one True pixel")

    lightness, ink_l = _srgb_to_lightness(rgb_arr), float(_srgb_to_lightness(ink))
    weights = valid_arr.astype(np.float64)
    sigma_px = SMOOTH_SIGMA_MM / mm_per_px
    denom = ndimage.gaussian_filter(weights, sigma=sigma_px, mode="constant", cval=0.0)
    num = ndimage.gaussian_filter(lightness * weights, sigma=sigma_px, mode="constant", cval=0.0)
    smooth = np.divide(num, denom, out=np.zeros_like(lightness), where=denom > 0.0)

    contrast = np.abs(smooth[valid_arr] - ink_l)
    contrast_p10 = float(np.percentile(contrast, 10))
    contrast_median = float(np.median(contrast))
    low_contrast_fraction = float(np.mean(contrast < LOW_CONTRAST_TH))

    interior = ndimage.binary_erosion(valid_arr, structure=np.ones((3, 3), dtype=bool), border_value=0)
    if np.any(interior):
        gx = ndimage.sobel(smooth, axis=1) / (8.0 * mm_per_px)
        gy = ndimage.sobel(smooth, axis=0) / (8.0 * mm_per_px)
        grad = np.hypot(gx, gy)[interior]
        edge_fraction = float(np.mean(grad >= EDGE_GRAD_TH))
        edge_p90 = float(np.percentile(grad, 90))
    else:
        edge_fraction, edge_p90 = 0.0, 0.0

    n_p10, n_low, n_edge = NEUTRAL_LIMITS
    r_p10, r_low, r_edge = RETAIN_LIMITS
    if contrast_p10 < n_p10 or low_contrast_fraction >= n_low or edge_fraction >= n_edge:
        recommendation = "neutral"
    elif contrast_p10 >= r_p10 and low_contrast_fraction <= r_low and edge_fraction <= r_edge:
        recommendation = "retain"
    else:
        recommendation = "attenuate"

    return {
        "contrast_p10": contrast_p10,
        "contrast_median": contrast_median,
        "low_contrast_fraction": low_contrast_fraction,
        "edge_fraction": edge_fraction,
        "edge_p90": edge_p90,
        "valid_pixels": int(np.count_nonzero(valid_arr)),
        "scale_mm": STROKE_SCALE_MM,
        "recommendation": recommendation,
    }
