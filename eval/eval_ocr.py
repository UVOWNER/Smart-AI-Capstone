"""OCR evaluation: Smart Study Vision Engine vs EasyOCR (vs Tesseract if installed) on public handwriting datasets.

Datasets (public, non-gated Hugging Face):
- English: Teklia/IAM-line (test split)
- Arabic:  johnlockejrr/KHATT_v1.0_dataset (test split) or ahmedheakl/arocrbench_khatt

Saves sampled images + ground truth .txt under datasets/ocr_{en,ar}/
and metrics under eval/results/ocr_results.json.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import random
import re
import shutil
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "hf"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import jiwer
import numpy as np
from PIL import Image, ImageFilter, ImageOps

from rag.ai_engine import DEFAULT_VISION_MODEL, get_model, image_part, run_inference as call_ai_engine, set_engine_profile
from rag.arabic_ocr import NUQTA_OLLAMA_MODEL, recognize_arabic_nuqta_bytes

RESULTS_DIR = ROOT / "eval" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Exact same prompts as server/ser2.js
PROMPTS = {
    "en": "Read the handwriting and write out the text. Keep line breaks. If a word is unclear, give your best guess. Output only the text.",
    "ar": "Transcribe the Arabic handwriting in this image verbatim, right to left, using standard Arabic letters only (no Urdu/Persian characters). Output ONLY the exact text visible in the image. Do NOT autocomplete alphabets, do NOT repeat phrases, and do NOT invent extra words.",
}

_AR_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)


def normalize_text(text: str, lang: str) -> str:
    """Consistent normalization applied identically to ground truth AND every OCR system."""
    t = text.strip()
    t = re.sub(r"\s+", " ", t)
    if lang == "ar":
        # Strip tashkeel (diacritics) and tatweel
        t = _AR_DIACRITICS.sub("", t)
        # Unify alef / ya / ta-marbuta / hamza carriers
        t = re.sub(r"[إأآٱ]", "ا", t)
        t = t.replace("ى", "ي").replace("ة", "ه")
        # Drop punctuation noise for word comparison consistency
        t = _PUNCT.sub(" ", t)
        t = re.sub(r"\s+", " ", t).strip()
    else:
        t = t.lower()
        t = _PUNCT.sub(" ", t)
        t = re.sub(r"\s+", " ", t).strip()
    return t


def compute_metrics(refs: list[str], hyps: list[str], lang: str) -> dict:
    n_refs = [normalize_text(r, lang) for r in refs]
    n_hyps = [normalize_text(h, lang) for h in hyps]
    # Filter out pairs where normalized reference is empty
    pairs = [(r, h) for r, h in zip(n_refs, n_hyps) if r]
    if not pairs:
        return {"n": 0}
    rs = [p[0] for p in pairs]
    hs = [p[1] for p in pairs]
    cer = float(jiwer.cer(rs, hs))
    wer = float(jiwer.wer(rs, hs))

    per_item_word_acc = []
    per_item_char_acc = []
    for r, h in pairs:
        c = float(jiwer.cer(r, h))
        w = float(jiwer.wer(r, h))
        per_item_char_acc.append(max(0.0, 1.0 - c) * 100.0)
        per_item_word_acc.append(max(0.0, 1.0 - w) * 100.0)

    return {
        "n": len(pairs),
        "cer": round(cer, 4),
        "wer": round(wer, 4),
        "char_accuracy_pct": round(max(0.0, 1.0 - cer) * 100.0, 2),
        "word_accuracy_pct": round(max(0.0, 1.0 - wer) * 100.0, 2),
        "per_item_word_acc_mean": round(statistics.mean(per_item_word_acc), 2),
        "per_item_word_acc_std": round(statistics.stdev(per_item_word_acc), 2) if len(per_item_word_acc) > 1 else 0.0,
        "per_item_char_acc_mean": round(statistics.mean(per_item_char_acc), 2),
        "per_item_char_acc_std": round(statistics.stdev(per_item_char_acc), 2) if len(per_item_char_acc) > 1 else 0.0,
    }


def load_hf_samples(dataset_id: str, split: str, text_col: str, n: int, seed: int, out_dir: Path, reverse_ar: bool = False) -> list[dict]:
    """Stream samples from HF (avoids downloading full GB archives) and save images + .txt."""
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / f"manifest_n{n}_s{seed}.json"
    if manifest_path.exists():
        items = json.loads(manifest_path.read_text(encoding="utf-8"))
        # Rewrite stale absolute paths when the project is moved to another laptop/drive (e.g. D:\smart-study-ai)
        for it in items:
            if not Path(it["image_path"]).exists():
                cand = out_dir / Path(it["image_path"]).name
                if cand.exists():
                    it["image_path"] = str(cand)
            if "text_path" in it and not Path(it["text_path"]).exists():
                tcand = out_dir / Path(it["text_path"]).name
                if tcand.exists():
                    it["text_path"] = str(tcand)
        if len(items) >= n and all(Path(it["image_path"]).exists() for it in items[:n]):
            print(f"[CACHE] Loaded {len(items[:n])} samples from {manifest_path}", flush=True)
            return items[:n]

    from datasets import load_dataset
    print(f"[DOWNLOAD] Streaming {dataset_id} ({split}) ...", flush=True)
    ds = load_dataset(dataset_id, split=split, streaming=True)
    # Take a pool of up to 400 rows to sample randomly with fixed seed
    pool = []
    pool_limit = max(n * 4, 300)
    for row in ds:
        txt = str(row.get(text_col, "") or "").strip()
        img = row.get("image")
        if not txt or img is None:
            continue
        if reverse_ar:
            txt = txt[::-1]
        pool.append((img, txt))
        if len(pool) >= pool_limit:
            break

    rng = random.Random(seed)
    rng.shuffle(pool)
    selected = pool[:n]

    items = []
    for i, (img, txt) in enumerate(selected):
        if not isinstance(img, Image.Image):
            img = Image.open(io.BytesIO(img["bytes"]))
        img = img.convert("RGB")
        # Upscale very tiny lines slightly? Keep original for fairness; encode clean JPEG
        ip = out_dir / f"sample_{i:03d}.jpg"
        tp = out_dir / f"sample_{i:03d}.txt"
        img.save(ip, format="JPEG", quality=95)
        tp.write_text(txt, encoding="utf-8")
        items.append({"idx": i, "image_path": str(ip), "text_path": str(tp), "gt": txt})

    manifest_path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[SAVED] {len(items)} samples to {out_dir}", flush=True)
    return items


def _prep_ocr_bytes(path: Path, lang: str) -> bytes:
    if lang != "ar":
        return path.read_bytes()
    img = Image.open(path).convert("RGB")
    w, h = img.size
    if h < 128:
        s = 128 / max(1, h)
        img = img.resize((int(w * s), int(h * s)), Image.Resampling.LANCZOS)
    img = ImageOps.autocontrast(img, cutoff=1)
    img = img.filter(ImageFilter.UnsharpMask(radius=1.2, percent=140, threshold=3))
    img = ImageOps.expand(img, border=28, fill="white")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=96)
    return buf.getvalue()


def run_ai_ocr(items: list[dict], lang: str) -> tuple[list[str], list[float]]:
    preds, lats = [], []
    prompt = PROMPTS[lang]
    for i, it in enumerate(items):
        b = _prep_ocr_bytes(Path(it["image_path"]), lang)
        try:
            text, ms, cached = call_ai_engine([image_part(b, "image/jpeg"), {"text": prompt}], {"maxOutputTokens": 512})
            preds.append(text.strip())
            lats.append(ms)
            tag = "cache" if cached else f"{ms:.0f}ms"
            if (i + 1) % 10 == 0 or i == 0:
                print(f"  [VisionEngine {lang}] {i+1}/{len(items)} ({tag})", flush=True)
        except Exception as e:
            print(f"  [VisionEngine {lang}] ERROR at {i}: {e}", flush=True)
            preds.append("")
            lats.append(0.0)
            if "429" in str(e):
                print("  [STOP] Hit persistent 429 quota limit; stopping calls early.", flush=True)
                break
    return preds, lats


def run_easyocr(items: list[dict], lang: str) -> tuple[list[str], list[float]]:
    import easyocr
    langs = ["ar", "en"] if lang == "ar" else ["en"]
    reader = easyocr.Reader(langs, gpu=False, verbose=False)
    preds, lats = [], []
    for i, it in enumerate(items):
        t0 = time.perf_counter()
        try:
            out = reader.readtext(it["image_path"], detail=0, paragraph=True)
            preds.append(" ".join(out).strip())
        except Exception as e:
            print(f"  [EasyOCR {lang}] ERROR at {i}: {e}", flush=True)
            preds.append("")
        lats.append((time.perf_counter() - t0) * 1000.0)
        if (i + 1) % 20 == 0 or i == 0:
            print(f"  [EasyOCR {lang}] {i+1}/{len(items)}", flush=True)
    return preds, lats


def run_tesseract(items: list[dict], lang: str) -> tuple[list[str], list[float]] | None:
    tess = shutil.which("tesseract") or (
        r"C:\Program Files\Tesseract-OCR\tesseract.exe"
        if Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe").exists()
        else None
    )
    if not tess:
        return None
    import pytesseract
    pytesseract.pytesseract.tesseract_cmd = tess
    tlang = "ara" if lang == "ar" else "eng"
    config = "--psm 7"
    if lang == "ar":
        local_tess = ROOT / "cache" / "tessdata"
        if (local_tess / "ara.traineddata").exists():
            os.environ["TESSDATA_PREFIX"] = str(local_tess)
            config = "--psm 7"
        elif not Path(r"C:\Program Files\Tesseract-OCR\tessdata\ara.traineddata").exists():
            return None
    preds, lats = [], []
    for i, it in enumerate(items):
        t0 = time.perf_counter()
        try:
            img = Image.open(it["image_path"])
            preds.append(pytesseract.image_to_string(img, lang=tlang, config=config).strip())
        except Exception as e:
            print(f"  [Tesseract {lang}] ERROR at {i}: {e}", flush=True)
            preds.append("")
        lats.append((time.perf_counter() - t0) * 1000.0)
    return preds, lats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["en", "ar", "both"], default="both")
    ap.add_argument("--n", type=int, default=60, help="Samples per language")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ar-dataset", default="johnlockejrr/KHATT_v1.0_dataset")
    ap.add_argument("--ar-split", default="test")
    ap.add_argument("--ar-text-col", default="text")
    ap.add_argument("--ar-reverse", action="store_true")
    ap.add_argument("--skip-easyocr", action="store_true")
    ap.add_argument("--skip-cloud", action="store_true")
    ap.add_argument("--edge", action="store_true", help="Run 100% offline Edge GPU production pipeline (qwen3.5:4b EN + Nuqta-4B AR)")
    args = ap.parse_args()

    if args.edge:
        set_engine_profile("edge_only")
        edge_out: dict = {
            "mode": "edge_only_production",
            "en_model": DEFAULT_VISION_MODEL,
            "ar_model": NUQTA_OLLAMA_MODEL,
            "seed": args.seed,
            "normalization": {
                "en": "lowercase, strip punctuation, collapse whitespace",
                "ar": "strip tashkeel/tatweel, unify alef, strip punctuation, collapse whitespace",
            },
        }
        langs = ["en", "ar"] if args.lang == "both" else [args.lang]
        for lang in langs:
            if lang == "en":
                items = load_hf_samples("Teklia/IAM-line", "test", "text", args.n, args.seed, ROOT / "datasets" / "ocr_en", reverse_ar=False)
                refs = [it["gt"] for it in items]
                preds, lats = [], []
                for i, it in enumerate(items):
                    b = Path(it["image_path"]).read_bytes()
                    txt, ms, _ = call_ai_engine(
                        [image_part(b, "image/jpeg"), {"text": PROMPTS["en"]}],
                        {"maxOutputTokens": 256},
                        model=DEFAULT_VISION_MODEL,
                        use_cache=False,
                        think=False,
                    )
                    preds.append(txt.strip())
                    lats.append(ms)
                    if (i + 1) % 15 == 0 or i == 0:
                        print(f"  [EDGE EN OCR] {i+1}/{len(items)} ({ms:.0f}ms)", flush=True)
                m = compute_metrics(refs, preds, "en")
                m["avg_latency_ms"] = round(statistics.mean(lats), 1)
                m["production_function"] = "rag.ai_engine.run_inference(model=qwen3.5:4b)"
                edge_out["en"] = m
                print(f"  >> EDGE EN OCR (qwen3.5:4b): {m}", flush=True)
            else:
                items = load_hf_samples(args.ar_dataset, args.ar_split, args.ar_text_col, args.n, args.seed, ROOT / "datasets" / "ocr_ar", reverse_ar=True)
                refs = [it["gt"] for it in items]
                preds, lats = [], []
                for i, it in enumerate(items):
                    b = Path(it["image_path"]).read_bytes()
                    txt, ms = recognize_arabic_nuqta_bytes(b)
                    preds.append(txt.strip())
                    lats.append(ms)
                    if (i + 1) % 15 == 0 or i == 0:
                        print(f"  [EDGE AR OCR Nuqta-4B] {i+1}/{len(items)} ({ms:.0f}ms)", flush=True)
                m = compute_metrics(refs, preds, "ar")
                m["avg_latency_ms"] = round(statistics.mean(lats), 1)
                m["production_function"] = "rag.arabic_ocr.recognize_arabic_nuqta_bytes"
                edge_out["ar"] = m
                print(f"  >> EDGE AR OCR (Nuqta-4B): {m}", flush=True)
        out_p = RESULTS_DIR / "edge_ocr_results.json"
        out_p.write_text(json.dumps(edge_out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nDONE EDGE OCR! Saved {out_p}", flush=True)
        return

    out_path = RESULTS_DIR / "ocr_results.json"
    summary = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    summary["model_id"] = get_model()
    summary["normalization"] = {
        "en": "lowercase, strip punctuation, collapse whitespace",
        "ar": "strip tashkeel/tatweel, unify alef (إأآٱ→ا), ى→ي, ة→ه, strip punctuation, collapse whitespace",
    }

    langs = ["en", "ar"] if args.lang == "both" else [args.lang]
    csv_rows = []

    for lang in langs:
        print(f"\n===== OCR EVAL: {lang.upper()} (n={args.n}, seed={args.seed}) =====", flush=True)
        if lang == "en":
            ds_id, split, col, rev = "Teklia/IAM-line", "test", "text", False
        else:
            ds_id, split, col, rev = args.ar_dataset, args.ar_split, args.ar_text_col, args.ar_reverse

        items = load_hf_samples(ds_id, split, col, args.n, args.seed, ROOT / "datasets" / f"ocr_{lang}", reverse_ar=rev)
        refs = [it["gt"] for it in items]

        lang_res: dict = {
            "dataset": ds_id,
            "split": split,
            "seed": args.seed,
            "requested_n": args.n,
            "systems": {},
        }

        if not args.skip_cloud:
            g_preds, g_lats = run_ai_ocr(items, lang)
            m = compute_metrics(refs[: len(g_preds)], g_preds, lang)
            m["avg_latency_ms"] = round(statistics.mean([x for x in g_lats if x > 0]), 1) if any(x > 0 for x in g_lats) else 0.0
            lang_res["systems"]["cloud_vision"] = m
            for i, p in enumerate(g_preds):
                csv_rows.append([lang, i, "cloud_vision", refs[i], p, round(g_lats[i], 1)])
            print(f"  >> VisionEngine ({lang}): {m}", flush=True)

        if not args.skip_easyocr:
            e_preds, e_lats = run_easyocr(items, lang)
            m = compute_metrics(refs, e_preds, lang)
            m["avg_latency_ms"] = round(statistics.mean(e_lats), 1) if e_lats else 0.0
            lang_res["systems"]["easyocr"] = m
            for i, p in enumerate(e_preds):
                csv_rows.append([lang, i, "easyocr", refs[i], p, round(e_lats[i], 1)])
            print(f"  >> EasyOCR ({lang}): {m}", flush=True)

        tess_out = run_tesseract(items, lang)
        if tess_out is not None:
            t_preds, t_lats = tess_out
            m = compute_metrics(refs, t_preds, lang)
            m["avg_latency_ms"] = round(statistics.mean(t_lats), 1) if t_lats else 0.0
            lang_res["systems"]["tesseract"] = m
            for i, p in enumerate(t_preds):
                csv_rows.append([lang, i, "tesseract", refs[i], p, round(t_lats[i], 1)])
            print(f"  >> Tesseract ({lang}): {m}", flush=True)
        else:
            lang_res["systems"]["tesseract"] = {"skipped": True, "reason": "Tesseract binary not installed"}

        summary[lang] = lang_res
        out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    csv_path = RESULTS_DIR / "ocr_samples.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["lang", "idx", "system", "ground_truth", "prediction", "latency_ms"])
        w.writerows(csv_rows)
    print(f"\nDONE! Saved {out_path} and {csv_path}", flush=True)


if __name__ == "__main__":
    main()
