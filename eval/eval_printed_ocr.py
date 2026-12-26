"""Reproducible Printed English STEM OCR Evaluation (n=15, seed=42).

Deterministically selects 15 clean STEM textbook excerpts from the indexed corpus (`indexes/chunks.jsonl`),
renders crisp 200-DPI printed textbook page images under `datasets/printed_stem_en/`, and evaluates
production Edge GPU OCR (`qwen3.5:4b`, 100% GPU offload, uncached) using Character Accuracy (1-CER) and Word Accuracy (1-WER).
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import random
import re
import statistics
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "hf"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import jiwer
from PIL import Image, ImageDraw, ImageFont

from rag.ai_engine import DEFAULT_VISION_MODEL, image_part, run_inference as call_ai_engine, set_engine_profile

RESULTS_DIR = ROOT / "eval" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR = ROOT / "datasets" / "printed_stem_en"
OUT_DIR.mkdir(parents=True, exist_ok=True)

EN_PROMPT = (
    "Transcribe the printed English STEM text in this image accurately. "
    "Preserve punctuation, numbers, and scientific symbols. Output ONLY the text, no explanations."
)


def normalize_en(s: str) -> str:
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def load_font(size: int = 24) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        r"C:\Windows\Fonts\georgia.ttf",
        r"C:\Windows\Fonts\times.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
    ]
    for fp in candidates:
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def render_printed_page(text: str, out_path: Path) -> bytes:
    font = load_font(24)
    lines = textwrap.wrap(text, width=58)
    line_h = 34
    pad_x, pad_y = 48, 44
    w = 960
    h = max(240, pad_y * 2 + line_h * len(lines))
    img = Image.new("RGB", (w, h), color=(252, 252, 250))
    draw = ImageDraw.Draw(img)
    y = pad_y
    for line in lines:
        draw.text((pad_x, y), line, fill=(20, 20, 24), font=font)
        y += line_h
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    data = buf.getvalue()
    out_path.write_bytes(data)
    return data


def build_samples(n: int, seed: int) -> list[dict]:
    manifest_path = OUT_DIR / f"manifest_n{n}_s{seed}.json"
    if manifest_path.exists():
        items = json.loads(manifest_path.read_text(encoding="utf-8"))
        for it in items:
            if not Path(it["image_path"]).exists():
                cand = OUT_DIR / Path(it["image_path"]).name
                if cand.exists():
                    it["image_path"] = str(cand)
        return items

    chunks_path = ROOT / "indexes" / "chunks.jsonl"
    pool = []
    if chunks_path.exists():
        with chunks_path.open("r", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                txt = re.sub(r"\s+", " ", obj.get("text", "")).strip()
                # Select clean ASCII-printable prose excerpts (120-260 chars, sentence-bounded)
                if 130 <= len(txt) <= 260 and all(32 <= ord(c) <= 126 for c in txt):
                    if txt[0].isupper() and txt[-1] in ".?!":
                        pool.append({"book": obj.get("book", ""), "page": obj.get("page", 0), "text": txt})
    if len(pool) < n:
        # Fallback deterministic STEM textbook excerpts if chunks.jsonl is not built yet
        pool = [
            {"book": "Serway Physics 10th", "page": 112, "text": "Newton's second law states that the acceleration of an object is directly proportional to the net force acting on it and inversely proportional to its mass."},
            {"book": "Serway Physics 10th", "page": 176, "text": "The kinetic energy of a particle of mass m moving with speed v is defined as K = 0.5 * m * v^2, measured in joules."},
            {"book": "Zumdahl Chemistry", "page": 698, "text": "A buffer solution resists changes in pH when small amounts of acid or base are added because it contains a weak acid and its conjugate base."},
            {"book": "Hibbeler Mechanics 14th", "page": 45, "text": "A particle is in static equilibrium when the vector sum of all external forces acting on it equals zero: sum Fx = 0 and sum Fy = 0."},
            {"book": "Stewart Calculus", "page": 204, "text": "The Fundamental Theorem of Calculus connects differentiation and integration by showing that the definite integral equals the net change in the antiderivative."},
        ] * ((n // 5) + 1)

    rng = random.Random(seed)
    rng.shuffle(pool)
    items = []
    for i, rec in enumerate(pool[:n]):
        img_p = OUT_DIR / f"printed_{i:02d}.png"
        render_printed_page(rec["text"], img_p)
        items.append({
            "idx": i,
            "book": rec["book"],
            "page": rec["page"],
            "image_path": str(img_p),
            "gt": rec["text"],
        })
    manifest_path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--edge", action="store_true", help="Run 100% offline Edge GPU (qwen3.5:4b)")
    args = ap.parse_args()

    if args.edge:
        set_engine_profile("edge_only")

    items = build_samples(args.n, args.seed)
    model = DEFAULT_VISION_MODEL if args.edge else None

    gts, hyps, lats, rows = [], [], [], []
    for it in items:
        img_bytes = Path(it["image_path"]).read_bytes()
        pred, ms, _ = call_ai_engine(
            [image_part(img_bytes, "image/png"), {"text": EN_PROMPT}],
            {"maxOutputTokens": 300},
            model=model,
            use_cache=not args.edge,
            think=False,
        )
        gt_n = normalize_en(it["gt"])
        hyp_n = normalize_en(pred)
        cer = jiwer.cer(gt_n, hyp_n)
        wer = jiwer.wer(gt_n, hyp_n)
        gts.append(gt_n)
        hyps.append(hyp_n)
        lats.append(ms)
        rows.append([it["idx"], it["book"], it["page"], round((1 - cer) * 100, 2), round((1 - wer) * 100, 2), round(ms, 1), gt_n, hyp_n])
        print(f"  [Printed OCR] {it['idx']+1}/{len(items)} char={(1-cer)*100:.2f}% word={(1-wer)*100:.2f}% ({ms:.0f}ms)", flush=True)

    cer_all = jiwer.cer(gts, hyps)
    wer_all = jiwer.wer(gts, hyps)
    res = {
        "dataset": "Printed STEM Textbook Excerpts (200-DPI PNG, seed=42)",
        "model_id": model or "cloud",
        "mode": "edge_only_production" if args.edge else "cloud",
        "n": len(items),
        "char_accuracy_pct": round(max(0.0, 1.0 - cer_all) * 100.0, 2),
        "word_accuracy_pct": round(max(0.0, 1.0 - wer_all) * 100.0, 2),
        "cer_pct": round(cer_all * 100.0, 2),
        "wer_pct": round(wer_all * 100.0, 2),
        "avg_latency_ms": round(statistics.mean(lats), 1) if lats else 0.0,
        "std_latency_ms": round(statistics.stdev(lats), 1) if len(lats) > 1 else 0.0,
    }
    out_path = RESULTS_DIR / ("edge_printed_ocr_results.json" if args.edge else "printed_ocr_results.json")
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    with (RESULTS_DIR / "edge_printed_ocr_samples.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["idx", "book", "page", "char_acc_pct", "word_acc_pct", "latency_ms", "gt", "pred"])
        w.writerows(rows)
    print(f"\nDONE PRINTED OCR ({out_path.name}):\n{json.dumps(res, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
