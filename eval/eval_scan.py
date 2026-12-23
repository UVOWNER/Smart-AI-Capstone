"""Evaluate CamScanner document edge detection on real or synthetic skewed page photos.

If user puts phone photos in datasets/scan_photos/, those are used directly.
Otherwise generates a small synthetic validation set with perspective skew and varied backgrounds
so the scanner pipeline is verified (and clearly labels them synthetic in results!).
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.scanner import scan_document_bytes

RESULTS_DIR = ROOT / "eval" / "results"
OUT_VIS = RESULTS_DIR / "scan_samples"
USER_PHOTOS = ROOT / "datasets" / "scan_photos"


def make_synthetic_pages(out_dir: Path, count: int = 8) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    paths = []
    for i in range(count):
        # Dark/textured desk background
        bg_color = (rng.randint(30, 80), rng.randint(35, 85), rng.randint(40, 95))
        canvas = np.full((900, 1200, 3), bg_color, dtype=np.uint8)
        noise = np.random.RandomState(42 + i).randint(-12, 12, canvas.shape, dtype=np.int16)
        canvas = np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        # White page with printed-looking lines
        pw, ph = 520, 720
        page = np.full((ph, pw, 3), (246, 245, 240), dtype=np.uint8)
        cv2.putText(page, f"Physics Note #{i+1}", (40, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (20, 20, 20), 2)
        for y in range(120, ph - 50, 40):
            line_w = rng.randint(280, pw - 90)
            cv2.line(page, (40, y), (40 + line_w, y), (45, 45, 45), 3)

        # Skewed quadrilateral inside the frame
        src = np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]])
        dst = np.float32([
            [rng.randint(210, 320), rng.randint(40, 120)],
            [rng.randint(780, 960), rng.randint(50, 150)],
            [rng.randint(820, 1020), rng.randint(740, 840)],
            [rng.randint(150, 300), rng.randint(730, 850)],
        ])
        M = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(page, M, (1200, 900))
        mask = np.zeros((ph, pw), dtype=np.uint8)
        mask[:] = 255
        wmask = cv2.warpPerspective(mask, M, (1200, 900)) > 127
        canvas[wmask] = warped[wmask]

        p = out_dir / f"synth_page_{i+1:02d}.jpg"
        cv2.imwrite(str(p), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        paths.append(p)
    return paths


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-n", type=int, default=30, help="Max photos to sample when real photos exceed this count")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if OUT_VIS.exists():
        shutil.rmtree(OUT_VIS, ignore_errors=True)
    OUT_VIS.mkdir(parents=True, exist_ok=True)
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    real_photos = sorted([p for p in USER_PHOTOS.glob("*") if p.suffix.lower() in exts]) if USER_PHOTOS.exists() else []
    total_available = len(real_photos)
    if real_photos:
        if len(real_photos) > args.max_n:
            rng = random.Random(args.seed)
            photos = sorted(rng.sample(real_photos, args.max_n))
        else:
            photos = real_photos
        source_type = "real_user_photos"
    else:
        photos = make_synthetic_pages(ROOT / "datasets" / "scan_synthetic", count=10)
        total_available = len(photos)
        source_type = "synthetic_skewed_pages"

    found_n = 0
    quad_n = 0
    lats = []
    details = []
    for p in photos:
        raw = p.read_bytes()
        out_bytes, meta = scan_document_bytes(raw, enhance=False)
        (OUT_VIS / f"{p.stem}_cropped.jpg").write_bytes(out_bytes)
        if meta["found"]:
            found_n += 1
        if meta["method"] == "quad":
            quad_n += 1
        lats.append(meta["latency_ms"])
        details.append({"file": p.name, **meta})

    res = {
        "source": source_type,
        "total_available": total_available,
        "seed": args.seed,
        "n": len(photos),
        "detected": found_n,
        "detection_rate_pct": round(100.0 * found_n / max(1, len(photos)), 2),
        "quad_exact": quad_n,
        "avg_latency_ms": round(statistics.mean(lats), 2) if lats else 0.0,
        "std_latency_ms": round(statistics.stdev(lats), 2) if len(lats) > 1 else 0.0,
        "samples": details,
    }
    (RESULTS_DIR / "scan_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "samples"}, indent=2))


if __name__ == "__main__":
    main()
