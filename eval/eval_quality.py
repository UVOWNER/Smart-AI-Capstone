"""Benchmark local OpenCV image quality detector (sharp vs blurry vs blank pages)."""
from __future__ import annotations

import json
import random
import statistics
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.quality import analyze_quality_bgr, apply_exif_orientation

RESULTS_DIR = ROOT / "eval" / "results"
USER_PHOTOS = ROOT / "datasets" / "scan_photos"


def main() -> None:
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    real_photos = sorted([p for p in USER_PHOTOS.glob("*") if p.suffix.lower() in exts])
    rng = random.Random(42)
    sample = sorted(rng.sample(real_photos, min(15, len(real_photos))))

    # Build balanced 45-image test set: 15 real sharp, 15 blurred copies, 15 synthetic blank/whiteboard pages
    rows=[]
    tp = tn = fp = fn = 0
    lats = []
    breakdown = {"sharp_real": [0, 0], "blurred": [0, 0], "blank": [0, 0]}

    for i, p in enumerate(sample):
        bgr, _ = apply_exif_orientation(p.read_bytes())

        # 1) Sharp real photo (expected ok=True)
        q_sharp = analyze_quality_bgr(bgr)
        lats.append(q_sharp["latency_ms"])
        breakdown["sharp_real"][1] += 1
        if q_sharp["ok"]:
            tn += 1
            breakdown["sharp_real"][0] += 1
        else:
            fp += 1

        # 2) Heavily blurred copy (expected is_blurry=True / ok=False)
        blurred = cv2.GaussianBlur(bgr, (51, 51), 18)
        q_blur = analyze_quality_bgr(blurred)
        lats.append(q_blur["latency_ms"])
        breakdown["blurred"][1] += 1
        if not q_blur["ok"] and q_blur["is_blurry"]:
            tp += 1
            breakdown["blurred"][0] += 1
        else:
            fn += 1

        # 3) Blank paper with realistic illumination gradient + subtle sensor noise (expected is_blank=True / ok=False)
        blank = np.full((900, 700, 3), rng.randint(205, 238), dtype=np.uint8)
        grad = np.linspace(-25, 25, 700, dtype=np.float32)[None, :, None]
        noise = np.random.RandomState(100 + i).randint(-4, 5, blank.shape)
        blank = np.clip(blank.astype(np.float32) + grad + noise, 0, 255).astype(np.uint8)
        q_blank = analyze_quality_bgr(blank)
        lats.append(q_blank["latency_ms"])
        breakdown["blank"][1] += 1
        if not q_blank["ok"] and q_blank["is_blank"]:
            tp += 1
            breakdown["blank"][0] += 1
        else:
            fn += 1

        for label, q, passed in [('sharp',q_sharp,q_sharp['ok']),('blur',q_blur,not q_blur['ok'] and q_blur['is_blurry']),('blank',q_blank,not q_blank['ok'] and q_blank['is_blank'])]:
            rows.append({'source':p.name,'type':label,'correct':passed,'quality':q})
    total = tp + tn + fp + fn
    acc = 100.0 * (tp + tn) / max(1, total)
    res = {
        "n": total,
        "accuracy_pct": round(acc, 2),
        "sharp_real_pass": f"{breakdown['sharp_real'][0]}/{breakdown['sharp_real'][1]}",
        "blurred_caught": f"{breakdown['blurred'][0]}/{breakdown['blurred'][1]}",
        "blank_caught": f"{breakdown['blank'][0]}/{breakdown['blank'][1]}",
        "confusion_matrix": {"tp_bad_caught": tp, "tn_good_passed": tn, "fp_false_alarm": fp, "fn_missed_bad": fn},
        "avg_latency_ms": round(statistics.mean(lats), 2),
        "std_latency_ms": round(statistics.stdev(lats), 2) if len(lats) > 1 else 0.0,
    }
    (ROOT/"eval/exhibition/quality.json").write_text(json.dumps({**res,"rows":rows}, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
