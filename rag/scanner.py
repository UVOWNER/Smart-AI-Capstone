"""Smart Study CamScanner Engine — real-time quad detection, perspective warp, auto-orientation & Magic Color shadow removal.

Two-pass strategy resilient to handwriting clutter, diagonal shadows, warm backgrounds, and border-touching pages:
1) Ink-removed, border-padded Canny edge detection -> largest convex 4-point quad.
2) Shadow-resilient LAB (L) + HSV (S) paper segmentation -> convex hull quad / minAreaRect fallback.
Plus:
- Fast live-viewfinder corner detection (`detect_quad_fast`, ~25 ms) for real-time CamScanner hover overlay
- Custom manual 4-corner warp (`corners_norm`) + explicit rotation (`rotate_deg`)
- True illumination-division "Magic Color" shadow removal (erases phone/hand shadows while preserving pen ink colors)
- Local quality metrics (blur, blank, brightness, shadow) returned in metadata
"""
from __future__ import annotations

import time
from typing import Any, Optional

import cv2
import numpy as np

from .quality import analyze_quality_bgr, apply_exif_orientation, detect_text_sideways


def _order_points(pts: np.ndarray) -> np.ndarray:
    """Return corners ordered as [top-left, top-right, bottom-right, bottom-left]."""
    points = np.float32(pts).reshape(4, 2)
    radial = points - points.mean(axis=0)
    ring = points[np.argsort(np.arctan2(radial[:, 1], radial[:, 0]))]
    return np.roll(ring, -np.argmin(ring.sum(axis=1)), axis=0)


def _valid_quad(rect: np.ndarray) -> bool:
    if not np.isfinite(rect).all() or not cv2.isContourConvex(rect):
        return False
    edges = np.roll(rect, -1, axis=0) - rect
    sides = np.linalg.norm(edges, axis=1)
    if min(sides) < 2 or min(sides / np.roll(sides, 2)) < .4:
        return False
    cosines = np.sum(edges * np.roll(edges, 1, axis=0), axis=1) / (sides * np.roll(sides, 1))
    return bool(max(abs(cosines)) <= .87)


def _four_point_transform(image: np.ndarray, pts: np.ndarray) -> np.ndarray:
    rect = _order_points(pts)
    (tl, tr, br, bl) = rect

    width_a = np.linalg.norm(br - bl)
    width_b = np.linalg.norm(tr - tl)
    max_width = max(int(width_a), int(width_b))

    height_a = np.linalg.norm(tr - br)
    height_b = np.linalg.norm(tl - bl)
    max_height = max(int(height_a), int(height_b))

    if max_width < 120 or max_height < 120:
        return image

    dst = np.array(
        [
            [0, 0],
            [max_width - 1, 0],
            [max_width - 1, max_height - 1],
            [0, max_height - 1],
        ],
        dtype="float32",
    )
    matrix = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, matrix, (max_width, max_height))


def _remove_shadows_and_enhance(img: np.ndarray, mode: str = "color") -> np.ndarray:
    """CamScanner-grade shadow removal: 'color'/'magic' (shadow-free crisp white paper + vivid ink) or 'bw'."""
    if mode == "original":
        return img

    if mode == "bw":
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        small = cv2.resize(gray, (max(64, w // 4), max(64, h // 4)))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))
        bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE, k)
        bg = cv2.GaussianBlur(bg, (31, 31), 0)
        bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)
        bg = np.maximum(bg, 25)
        norm = np.clip((gray.astype(np.float32) / bg.astype(np.float32)) * 255.0, 0, 255).astype(np.uint8)
        return cv2.adaptiveThreshold(
            norm, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 12
        )

    # Magic Color: per-channel illumination division completely erases diagonal phone/hand shadows
    # while keeping blue/red/black pen & pencil ink crisp and natural on clean white paper.
    h, w = img.shape[:2]
    small_w, small_h = max(64, w // 4), max(64, h // 4)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (27, 27))

    out_channels = []
    for ch in cv2.split(img):
        ch_small = cv2.resize(ch, (small_w, small_h))
        bg_small = cv2.morphologyEx(ch_small, cv2.MORPH_CLOSE, k)
        bg_small = cv2.GaussianBlur(bg_small, (35, 35), 0)
        bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
        bg = np.maximum(bg, 30)
        # Illumination normalization -> paper background becomes ~248 while dark ink stays dark
        norm = np.clip((ch.astype(np.float32) / bg.astype(np.float32)) * 252.0, 0, 255).astype(np.uint8)
        out_channels.append(norm)

    shadow_free = cv2.merge(out_channels)

    # Gentle white-paper push & ink contrast stretch in LAB L-channel
    lab = cv2.cvtColor(shadow_free, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    p_lo = float(np.percentile(l_ch, 1.5))
    p_hi = float(np.percentile(l_ch, 92.0))
    if p_hi - p_lo > 20.0:
        l_stretched = np.clip((l_ch.astype(np.float32) - p_lo) * (255.0 / (p_hi - p_lo)), 0, 255).astype(np.uint8)
    else:
        l_stretched = l_ch
    # Blend slightly for natural tonal gradation
    l_out = cv2.addWeighted(l_stretched, 0.85, l_ch, 0.15, 0)
    merged = cv2.merge((l_out, a_ch, b_ch))
    enhanced = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    # Crisp unsharp mask for handwriting clarity
    blur = cv2.GaussianBlur(enhanced, (0, 0), 1.1)
    return cv2.addWeighted(enhanced, 1.35, blur, -0.35, 0)


def _unpad_and_validate(
    pts_padded: np.ndarray, pad: int, small_w: int, small_h: int, scale: float
) -> np.ndarray | None:
    pts = pts_padded.astype("float32") - float(pad)
    pts[:, 0] = np.clip(pts[:, 0], 0, small_w - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, small_h - 1)
    rect = _order_points(pts)
    if not _valid_quad(rect):
        return None
    (tl, tr, br, bl) = rect
    out_w = max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)) / scale
    out_h = max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)) / scale
    if min(out_w, out_h) < 160:
        return None
    aspect = out_w / max(out_h, 1.0)
    if aspect < 0.25 or aspect > 4.0:
        return None
    return rect / scale


def _pass1_canny_quad(
    gray_clean: np.ndarray,
    pad: int,
    small_w: int,
    small_h: int,
    scale: float,
    min_area_ratio: float,
) -> np.ndarray | None:
    small_area = small_w * small_h
    padded = cv2.copyMakeBorder(gray_clean, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    blur = cv2.GaussianBlur(padded, (5, 5), 0)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

    for low, high in ((50, 150), (30, 100)):
        edges = cv2.Canny(blur, low, high)
        closed = cv2.dilate(edges, kernel, iterations=2)
        closed = cv2.erode(closed, kernel, iterations=1)
        cnts, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:10]
        for c in cnts:
            area = cv2.contourArea(c)
            if area < small_area * min_area_ratio:
                break
            if area > small_area * 0.97:
                continue
            peri = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.02 * peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                quad = _unpad_and_validate(approx.reshape(4, 2), pad, small_w, small_h, scale)
                if quad is not None:
                    return quad
    return None


def _pass2_paper_mask(
    bgr_clean: np.ndarray,
    pad: int,
    small_w: int,
    small_h: int,
    scale: float,
    min_area_ratio: float,
) -> tuple[np.ndarray | None, str]:
    small_area = small_w * small_h

    lab = cv2.cvtColor(bgr_clean, cv2.COLOR_BGR2LAB)
    l_ch = lab[:, :, 0]
    a_ch = lab[:, :, 1].astype(np.float32) - 128.0
    b_ch = lab[:, :, 2].astype(np.float32) - 128.0
    chroma = np.sqrt(a_ch * a_ch + b_ch * b_ch)
    hsv = cv2.cvtColor(bgr_clean, cv2.COLOR_BGR2HSV)
    s_ch = hsv[:, :, 1]

    # Penalize colorful/warm backgrounds (blankets, wood desks, skin) harder than shadowed neutral white paper
    paper_score = l_ch.astype(np.float32) - 1.15 * s_ch.astype(np.float32) - 0.8 * chroma
    ps_min, ps_max = float(paper_score.min()), float(paper_score.max())
    if ps_max - ps_min < 1.0:
        return None, "none"
    ps_u8 = ((paper_score - ps_min) / (ps_max - ps_min) * 255.0).astype(np.uint8)

    _, mask_ps = cv2.threshold(ps_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, mask_l = cv2.threshold(l_ch, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask_shadow = ((s_ch < 42) & (chroma < 22) & (l_ch > np.percentile(l_ch, 25))).astype(np.uint8) * 255

    candidates = [
        cv2.bitwise_or(mask_ps, mask_shadow),
        cv2.bitwise_or(mask_ps, mask_l),
    ]
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
    k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))

    for mask in candidates:
        padded = cv2.copyMakeBorder(mask, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
        padded = cv2.morphologyEx(padded, cv2.MORPH_CLOSE, k_close)
        padded = cv2.morphologyEx(padded, cv2.MORPH_OPEN, k_open)
        cnts, _ = cv2.findContours(padded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        cnts = sorted(cnts, key=cv2.contourArea, reverse=True)
        for c in cnts[:5]:
            area = cv2.contourArea(c)
            if area < small_area * min_area_ratio:
                break
            if area > small_area * 0.97:
                continue
            hull = cv2.convexHull(c)
            peri = cv2.arcLength(hull, True)
            for eps in (0.02, 0.03, 0.04, 0.05, 0.06):
                approx = cv2.approxPolyDP(hull, eps * peri, True)
                if len(approx) == 4 and cv2.isContourConvex(approx):
                    quad = _unpad_and_validate(approx.reshape(4, 2), pad, small_w, small_h, scale)
                    if quad is not None:
                        return quad, "mask_quad"
            rect = cv2.minAreaRect(hull)
            box = cv2.boxPoints(rect)
            quad = _unpad_and_validate(box, pad, small_w, small_h, scale)
            if quad is not None:
                return quad, "mask_rect"

    return None, "none"


def _detect_quad(orig: np.ndarray, max_dim: float = 800.0, min_area_ratio: float = 0.20) -> tuple[np.ndarray | None, str]:
    h, w = orig.shape[:2]
    scale = min(1.0, max_dim / max(h, w))
    small = cv2.resize(orig, (int(w * scale), int(h * scale))) if scale < 1.0 else orig.copy()
    sh, sw = small.shape[:2]
    pad = 12

    k_size = 11 if max_dim <= 500 else 15
    k_ink = cv2.getStructuringElement(cv2.MORPH_RECT, (k_size, k_size))
    bgr_clean = cv2.morphologyEx(small, cv2.MORPH_CLOSE, k_ink)
    gray_clean = cv2.cvtColor(bgr_clean, cv2.COLOR_BGR2GRAY)

    quad = _pass1_canny_quad(gray_clean, pad, sw, sh, scale, min_area_ratio)
    if quad is not None:
        return quad, "quad"
    return _pass2_paper_mask(bgr_clean, pad, sw, sh, scale, min_area_ratio)


def detect_quad_fast(image_bytes: bytes, min_area_ratio: float = 0.14) -> dict[str, Any]:
    """Ultra-fast (~25 ms) live-viewfinder quad & quality detector for real-time CamScanner hover overlay."""
    t0 = time.perf_counter()
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    orig = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if orig is None:
        raise ValueError("Invalid image bytes")

    h, w = orig.shape[:2]
    quad, method = _detect_quad(orig, max_dim=480.0, min_area_ratio=min_area_ratio)
    quality = analyze_quality_bgr(orig)
    recovered = False

    corners_norm = None
    if quad is not None:
        ordered = _order_points(quad)
        corners_norm = [[round(float(x) / w, 4), round(float(y) / h, 4)] for x, y in ordered]

    return {
        "found": quad is not None,
        "method": method,
        "corners_norm": corners_norm,
        "recovered": recovered,
        "input_size": [w, h],
        "quality": quality,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def scan_document_bytes(
    image_bytes: bytes,
    enhance: bool = False,
    enhance_mode: str = "color",
    auto_orient: bool = True,
    min_area_ratio: float = 0.20,
    jpeg_quality: int = 92,
    corners_norm: Optional[list[list[float]]] = None,
    rotate_deg: int = 0,
) -> tuple[bytes, dict[str, Any]]:
    """Detect page edges (or use custom 4 corners), perspective-warp, auto-orient, and remove shadows."""
    t0 = time.perf_counter()
    orig, exif_rotated = apply_exif_orientation(image_bytes)
    h, w = orig.shape[:2]

    if corners_norm and len(corners_norm) == 4:
        quad = np.array([[float(pt[0]) * w, float(pt[1]) * h] for pt in corners_norm], dtype="float32")
        if (not _valid_quad(_order_points(quad)) or np.any(quad < 0) or np.any(quad > [w, h])
                or min(np.linalg.norm(np.roll(_order_points(quad),1,axis=0)-_order_points(quad),axis=1)) < 120):
            raise ValueError('Adjust the four corners to form a larger, unbroken page.')
        method = "manual_quad"
    else:
        quad, method = _detect_quad(orig, max_dim=800.0, min_area_ratio=min_area_ratio)

    found = quad is not None
    if found:
        assert quad is not None
        ordered = _order_points(quad)
        out = _four_point_transform(orig, ordered)
        corners = ordered.round(1).tolist()
        corners_n = [[round(float(x) / w, 4), round(float(y) / h, 4)] for x, y in ordered]
    else:
        out = orig
        corners = None
        corners_n = [[0.03, 0.03], [0.97, 0.03], [0.97, 0.97], [0.03, 0.97]]

    auto_rotated_90 = False
    rot = int(rotate_deg or 0) % 360
    if rot == 90:
        out = cv2.rotate(out, cv2.ROTATE_90_CLOCKWISE)
    elif rot == 180:
        out = cv2.rotate(out, cv2.ROTATE_180)
    elif rot == 270:
        out = cv2.rotate(out, cv2.ROTATE_90_COUNTERCLOCKWISE)
    elif auto_orient and detect_text_sideways(out):
        out = cv2.rotate(out, cv2.ROTATE_90_COUNTERCLOCKWISE)
        auto_rotated_90 = True

    quality = analyze_quality_bgr(out)
    recovered = False
    if found and not quality['ok'] and method != 'manual_quad':
        before = analyze_quality_bgr(orig)
        if before['ok']:
            out, quality = orig, before
            found, recovered, auto_rotated_90 = False, True, False
            corners, corners_n, method = None, None, 'original_recovered'
            quality['warnings'].append('Crop rejected. Review the original frame.')

    if enhance and enhance_mode != "original":
        candidate = _remove_shadows_and_enhance(out, mode=enhance_mode)
        if quality['ok'] and not analyze_quality_bgr(cv2.cvtColor(candidate, cv2.COLOR_GRAY2BGR) if candidate.ndim == 2 else candidate)['ok']:
            enhance = False
            quality['warnings'].append('Original contrast retained to preserve detail.')
        else:
            out = candidate

    ok, buf = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
    if not ok:
        raise RuntimeError("Failed to encode output JPEG")

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    meta = {
        "found": found,
        "method": method,
        "corners": corners,
        "corners_norm": corners_n,
        "exif_rotated": exif_rotated,
        "auto_rotated_90": auto_rotated_90,
        "recovered": recovered,
        "input_size": [w, h],
        "output_size": [int(out.shape[1]), int(out.shape[0])],
        "enhanced": enhance and enhance_mode != "original",
        "enhance_mode": enhance_mode,
        "quality": quality,
        "latency_ms": latency_ms,
    }
    return buf.tobytes(), meta
