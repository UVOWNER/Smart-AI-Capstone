"""Local OpenCV image quality analyzer & auto-orientation helper (CPU, <100 ms).

Detects:
- Blurry / out-of-focus photos (Laplacian variance)
- Blank / low-ink pages (adaptive threshold dark-pixel ratio)
- Underexposed / overexposed lighting & harsh shadow contrast
- Sideways (90°/270°) text pages via horizontal vs vertical projection profile variance
"""
from __future__ import annotations

import io
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps


def apply_exif_orientation(image_bytes: bytes) -> tuple[np.ndarray, bool]:
    """Decode image applying EXIF orientation tag so phone photos aren't rotated weirdly."""
    try:
        pil = Image.open(io.BytesIO(image_bytes))
        exif = pil.getexif()
        orig_orient = exif.get(274, 1) if exif else 1
        pil = ImageOps.exif_transpose(pil).convert("RGB")
        bgr = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
        return bgr, (orig_orient not in (1, None))
    except Exception:
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Could not decode image")
        return bgr, False


def detect_text_sideways(bgr: np.ndarray) -> bool:
    """Heuristic: horizontal text lines have MUCH higher horizontal projection variance than vertical.

    Returns True if vertical projection variance strongly exceeds horizontal projection variance,
    indicating text lines are running vertically (image rotated 90° or 270°).
    """
    h, w = bgr.shape[:2]
    scale = min(1.0, 600.0 / max(h, w))
    small = cv2.resize(bgr, (int(w * scale), int(h * scale))) if scale < 1.0 else bgr
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    # Crop central 70% to avoid background/desk borders biasing projection
    sh, sw = gray.shape
    roi = gray[int(sh * 0.15) : int(sh * 0.85), int(sw * 0.15) : int(sw * 0.85)]
    if roi.size == 0:
        return False

    # Binary ink mask (text strokes = 255)
    bw = cv2.adaptiveThreshold(
        roi, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 12
    )
    # Remove single-pixel speckle noise
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    # Normalize projections to compare fairly across non-square ROIs
    row_proj = bw.mean(axis=1)
    col_proj = bw.mean(axis=0)
    # Use gradient energy (line-to-gap transitions) — robust to uniform shadows/margins
    row_var = float(np.var(row_proj))
    col_var = float(np.var(col_proj))

    # Strong margin (1.6x) to avoid false rotations on square/sparse pages
    return col_var > row_var * 1.6 and col_var > 40.0


def analyze_quality_bgr(bgr: np.ndarray) -> dict[str, Any]:
    """Run local OpenCV quality checks on a BGR image."""
    t0 = time.perf_counter()
    h, w = bgr.shape[:2]
    scale = min(1.0, 900.0 / max(h, w))
    small = cv2.resize(bgr, (int(w * scale), int(h * scale))) if scale < 1.0 else bgr
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    # Center ROI for content metrics
    sh, sw = gray.shape
    roi = gray[int(sh * 0.10) : int(sh * 0.90), int(sw * 0.10) : int(sw * 0.90)]

    # 1. Focus / Blur via Laplacian variance
    lap_var = float(cv2.Laplacian(roi, cv2.CV_64F).var())
    is_blurry = lap_var < 55.0

    # 2. Blank / low-ink detection via local dark-stroke ratio
    bw = cv2.adaptiveThreshold(
        roi, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 15
    )
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    ink_ratio = float(np.count_nonzero(bw)) / max(1, bw.size)
    is_blank = ink_ratio < 0.006

    # 3. Exposure & shadow harshness
    mean_brightness = float(roi.mean())
    p10, p90 = float(np.percentile(roi, 10)), float(np.percentile(roi, 90))
    is_too_dark = mean_brightness < 65.0
    # A white sheet with dark strokes is often a clean scan.
    dark_strokes = float(np.mean(roi < 150))
    is_too_bright = mean_brightness > 242.0 and dark_strokes < 0.002
    is_blank = is_blank or (is_too_bright and dark_strokes < 0.0003)
    if mean_brightness > 242 and ink_ratio < .025:
        # Reject rows of isolated dots from ruled sheets, while keeping connected pen strokes.
        _, _, stats, _ = cv2.connectedComponentsWithStats((roi < 150).astype(np.uint8))
        if not np.any(stats[1:, cv2.CC_STAT_AREA] >= 12):
            is_blank = True
    has_harsh_shadow = (p90 - p10) > 110.0 and p10 < 105.0 and p90 > 185.0

    # 4. Sideways text check
    is_sideways = (not is_blank) and detect_text_sideways(small)

    warnings: list[str] = []
    if is_blank:
        warnings.append("Page appears blank or has almost no visible text")
    elif is_blurry:
        warnings.append(f"Image looks blurry (sharpness={lap_var:.1f} < 55)")
    if is_too_dark:
        warnings.append("Image is too dark — turn on flash or improve lighting")
    elif is_too_bright:
        warnings.append("Image is overexposed / washed out")
    if has_harsh_shadow:
        warnings.append("Strong shadow detected — shadow removal recommended")
    if is_sideways:
        warnings.append("Text lines appear sideways (90° rotated)")

    ok = (not is_blank) and (not is_blurry) and (not is_too_dark) and (not is_too_bright)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "ok": ok,
        "is_blurry": is_blurry,
        "is_blank": is_blank,
        "is_too_dark": is_too_dark,
        "is_too_bright": is_too_bright,
        "has_harsh_shadow": has_harsh_shadow,
        "is_sideways": is_sideways,
        "sharpness_laplacian": round(lap_var, 2),
        "ink_ratio": round(ink_ratio, 5),
        "mean_brightness": round(mean_brightness, 1),
        "warnings": warnings,
        "latency_ms": latency_ms,
    }


def analyze_quality_bytes(image_bytes: bytes) -> dict[str, Any]:
    bgr, exif_rotated = apply_exif_orientation(image_bytes)
    res = analyze_quality_bgr(bgr)
    res["exif_rotated"] = exif_rotated
    return res
