"""Run EasyOCR baseline on cached EN & AR manifests and MERGE into ocr_results.json / ocr_samples.csv.

Never overwrites gemini, gemini_strict, or tesseract entries!
"""
from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.eval_ocr import compute_metrics, run_easyocr

RESULTS_DIR = ROOT / "eval" / "results"


def main() -> None:
    out_path = RESULTS_DIR / "ocr_results.json"
    data = json.loads(out_path.read_text(encoding="utf-8"))
    csv_path = RESULTS_DIR / "ocr_samples.csv"
    existing_rows = [
        r for r in csv.reader(csv_path.open(encoding="utf-8-sig"))
        if not (r and len(r) > 2 and r[2] == "easyocr")
    ]

    for lang in ("en", "ar"):
        manifest = ROOT / "datasets" / f"ocr_{lang}" / "manifest_n60_s42.json"
        if not manifest.exists():
            print(f"[SKIP] missing {manifest}", flush=True)
            continue
        items = json.loads(manifest.read_text(encoding="utf-8"))
        refs = [it["gt"] for it in items]
        print(f"\n===== EasyOCR baseline: {lang.upper()} (n={len(items)}) =====", flush=True)
        preds, lats = run_easyocr(items, lang)
        m = compute_metrics(refs, preds, lang)
        m["avg_latency_ms"] = round(statistics.mean(lats), 1) if lats else 0.0
        print(f"  >> EasyOCR ({lang}): {m}", flush=True)

        data[lang]["systems"]["easyocr"] = m
        out_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

        for i, p in enumerate(preds):
            existing_rows.append([lang, i, "easyocr", refs[i], p, round(lats[i], 1)])

    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f).writerows(existing_rows)
    print("\nDONE merging EasyOCR into ocr_results.json and ocr_samples.csv", flush=True)


if __name__ == "__main__":
    main()
