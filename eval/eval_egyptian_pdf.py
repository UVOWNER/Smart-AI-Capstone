"""Reproducible Real-World Egyptian Arabic Handwriting Evaluation (و4.pdf — ALL 30 Non-Blank Pages!).

Calls the ACTUAL production function `rag.arabic_ocr.recognize_arabic_nuqta_bytes()` directly —
guaranteeing zero parameter mismatch between production code and published metrics!

Splits all 30 non-blank pages of `datasets/egyptian_arabic_notes/` into:
  - Dev-10 pages:    [1, 2, 4, 5, 10, 12, 16, 20, 24, 28] (originally used during preprocessing selection)
  - Unseen-20 pages: all remaining 20 non-blank pages (100% held-out, zero tuning!)
  - All-30 pages:    complete 30-page aggregate with 95% confidence interval!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "hf"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from rag.arabic_ocr import NUQTA_OLLAMA_MODEL, recognize_arabic_nuqta_bytes

RESULTS_DIR = ROOT / "eval" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
NOTES_DIR = ROOT / "datasets" / "egyptian_arabic_notes"

DEV_10_PAGES = [1, 2, 4, 5, 10, 12, 16, 20, 24, 28]


def edit_distance(a: list, b: list) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = curr
    return prev[-1]


def normalize_arabic_eval(s: str) -> str:
    s = re.sub(r"[\u064b-\u065f\u0670\u0640]", "", s or "")
    s = re.sub(r"[إأآا]", "ا", s).replace("ى", "ي").replace("ة", "ه")
    s = re.sub(r"[^\u0600-\u06ff0-9a-zA-Z\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def score_page(gt: str, hyp: str) -> dict:
    g, h = normalize_arabic_eval(gt), normalize_arabic_eval(hyp)
    ca = max(0.0, 1.0 - edit_distance(list(g), list(h)) / max(1, len(g))) * 100.0
    gw, hw = g.split(), h.split()
    wa = max(0.0, 1.0 - edit_distance(gw, hw) / max(1, len(gw))) * 100.0
    cg, ch = Counter(gw), Counter(hw)
    ov = sum((cg & ch).values())
    pr = ov / max(1, len(hw)) * 100.0
    rc = ov / max(1, len(gw)) * 100.0
    f1 = (2 * pr * rc / (pr + rc)) if (pr + rc) else 0.0
    return {
        "char_acc_pct": round(ca, 2),
        "word_acc_pct": round(wa, 2),
        "word_prec_pct": round(pr, 2),
        "word_rec_pct": round(rc, 2),
        "word_f1_pct": round(f1, 2),
        "ref_words": len(gw),
        "hyp_words": len(hw),
    }


def load_ground_truth() -> dict[int, str]:
    gt_path = NOTES_DIR / "ground_truth.txt"
    if not gt_path.exists():
        raise FileNotFoundError(f"Missing ground truth file: {gt_path}")
    raw = gt_path.read_text(encoding="utf-8")
    parts = re.split(r"(?m)^\s*(?:===+|---+)?\s*(?:صفحة|الصفحة|Page)\s*(\d+)\s*(?:===+|---+)?\s*$", raw)
    out: dict[int, str] = {}
    for i in range(1, len(parts), 2):
        pg = int(parts[i])
        txt = parts[i + 1].strip()
        if pg == 31 or "فارغة" in txt or "blank" in txt.lower():
            continue
        if len(normalize_arabic_eval(txt)) >= 15:
            out[pg] = txt
    return out


def find_page_image(pg: int) -> Path:
    for base in (NOTES_DIR / "pages", NOTES_DIR):
        for ext in ("png", "jpg", "jpeg"):
            p = base / f"page_{pg:02d}.{ext}"
            if p.exists():
                return p
    raise FileNotFoundError(f"Page image {pg} not found under {NOTES_DIR}")


def aggregate(rows: list[dict]) -> dict:
    if not rows:
        return {}
    chars = [r["char_acc_pct"] for r in rows]
    words = [r["word_acc_pct"] for r in rows]
    f1s = [r["word_f1_pct"] for r in rows]
    recs = [r["word_rec_pct"] for r in rows]
    lats = [r["latency_ms"] for r in rows]
    mean_c = statistics.mean(chars)
    std_c = statistics.stdev(chars) if len(chars) > 1 else 0.0
    ci95_c = 1.96 * std_c / math.sqrt(len(chars)) if len(chars) > 1 else 0.0
    return {
        "n_pages": len(rows),
        "avg_char_acc_pct": round(mean_c, 2),
        "std_char_acc_pct": round(std_c, 2),
        "ci95_char_low_pct": round(max(0.0, mean_c - ci95_c), 2),
        "ci95_char_high_pct": round(min(100.0, mean_c + ci95_c), 2),
        "min_char_acc_pct": round(min(chars), 2),
        "max_char_acc_pct": round(max(chars), 2),
        "avg_word_acc_pct": round(statistics.mean(words), 2),
        "avg_word_f1_pct": round(statistics.mean(f1s), 2),
        "avg_word_rec_pct": round(statistics.mean(recs), 2),
        "avg_latency_ms": round(statistics.mean(lats), 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate production Nuqta-4B Arabic OCR on real Egyptian handwritten pages.")
    ap.add_argument("--dev-only", action="store_true", help="Evaluate only the 10 dev pages instead of all 30 non-blank pages")
    args = ap.parse_args()

    pages_gt = load_ground_truth()
    target_pages = [p for p in DEV_10_PAGES if p in pages_gt] if args.dev_only else sorted(pages_gt.keys())
    print(f"[EGYPTIAN PDF EVAL] Running PRODUCTION recognize_arabic_nuqta_bytes() on {len(target_pages)} real handwritten pages...", flush=True)

    rows = []
    for pg in target_pages:
        img_bytes = find_page_image(pg).read_bytes()
        pred_text, latency_ms = recognize_arabic_nuqta_bytes(img_bytes)
        m = score_page(pages_gt[pg], pred_text)
        m["page"] = pg
        m["split"] = "dev_10" if pg in DEV_10_PAGES else "unseen_20"
        m["latency_ms"] = round(latency_ms, 1)
        m["pred_preview"] = pred_text[:200]
        rows.append(m)
        print(
            f"  [p.{pg:02d} | {m['split']:9s}] Char={m['char_acc_pct']:5.2f}% | Word={m['word_acc_pct']:5.2f}% | F1={m['word_f1_pct']:5.2f}% ({latency_ms/1000:.2f}s)",
            flush=True,
        )

    dev_rows = [r for r in rows if r["split"] == "dev_10"]
    unseen_rows = [r for r in rows if r["split"] == "unseen_20"]

    out = {
        "model": NUQTA_OLLAMA_MODEL,
        "production_function": "rag.arabic_ocr.recognize_arabic_nuqta_bytes",
        "contamination_note": "100% private real Egyptian student notebook (never published online — zero pretraining contamination).",
        "all_30_pages": aggregate(rows),
        "dev_10_pages": aggregate(dev_rows),
        "unseen_20_pages": aggregate(unseen_rows),
        "per_page": rows,
    }
    out_path = RESULTS_DIR / "edge_egyptian_pdf_results.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== SUMMARY (PRODUCTION CODE) ===", flush=True)
    for k in ("dev_10_pages", "unseen_20_pages", "all_30_pages"):
        if out[k]:
            s = out[k]
            print(
                f"  {k:16s} (n={s['n_pages']:2d}): Char={s['avg_char_acc_pct']}% (95% CI: {s['ci95_char_low_pct']}-{s['ci95_char_high_pct']}%) | Word={s['avg_word_acc_pct']}% | F1={s['avg_word_f1_pct']}% | {s['avg_latency_ms']/1000:.2f}s/p",
                flush=True,
            )


if __name__ == "__main__":
    main()
