"""Comprehensive Local Edge GPU Arabic OCR Benchmark on KHATT v1.0 (n=60, seed=42).

Compares on the exact same 60 KHATT samples & normalization as eval_ocr.py:
  1. Qari-OCR-v0.3-VL-2B-Instruct (PyTorch CUDA — Arabic specialist)
  2. gemma3:4b (Ollama 100% GPU + 2x Lanczos upscaling + white border + repeat_penalty)
  3. qwen2.5vl:7b (Ollama GPU + 2x Lanczos upscaling + white border + repeat_penalty)

Saves full results to eval/results_local_smart/arabic_ocr_comparison.json.
"""
from __future__ import annotations

import io
import json
import os
import statistics
import sys
import time
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "hf"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from eval.eval_ocr import PROMPTS, compute_metrics, load_hf_samples
from rag.ai_engine import _call_local_gpu, image_part

OUT_DIR = ROOT / "eval" / "results_local_smart"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def preprocess_line_jpeg(path: Path, min_h: int = 96) -> bytes:
    img = Image.open(path).convert("RGB")
    w, h = img.size
    if h < min_h:
        s = min_h / max(1, h)
        img = img.resize((max(1, int(w * s)), max(1, int(h * s))), Image.Resampling.LANCZOS)
    img = ImageOps.expand(img, border=24, fill="white")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def eval_qari(items: list[dict], refs: list[str]) -> dict:
    from rag.arabic_ocr import is_downloaded, recognize_arabic_bytes, unload_model
    if not is_downloaded():
        return {"skipped": True, "reason": "Qari-OCR not downloaded"}
    preds, lats = [], []
    print("\n=== [Local Arabic OCR] Qari-OCR-v0.3-VL-2B (PyTorch CUDA) ===", flush=True)
    for i, it in enumerate(items):
        raw = Path(it["image_path"]).read_bytes()
        try:
            txt, ms = recognize_arabic_bytes(raw, max_new_tokens=160)
            preds.append(txt)
            lats.append(ms)
        except Exception as e:
            print(f"  [Qari] ERROR at {i}: {e}", flush=True)
            preds.append("")
            lats.append(0.0)
        if (i + 1) % 10 == 0 or i == 0:
            print(f"  [Qari] {i+1}/{len(items)} ({lats[-1]:.0f}ms) -> {preds[-1][:45]}", flush=True)
    unload_model()
    m = compute_metrics(refs, preds, "ar")
    m["avg_latency_ms"] = round(statistics.mean([x for x in lats if x > 0]), 1) if any(x > 0 for x in lats) else 0.0
    print("  >> Qari-OCR:", m, flush=True)
    return {"metrics": m, "preds": preds, "lats": lats}


def eval_ollama_vision(model: str, items: list[dict], refs: list[str]) -> dict:
    preds, lats = [], []
    print(f"\n=== [Local Arabic OCR] {model} (2x upscale + repeat_penalty=1.15) ===", flush=True)
    prompt = PROMPTS["ar"]
    cfg = {"temperature": 0, "maxOutputTokens": 160, "repeat_penalty": 1.18}
    for i, it in enumerate(items):
        jpg = preprocess_line_jpeg(Path(it["image_path"]))
        try:
            txt, ms = _call_local_gpu([image_part(jpg, "image/jpeg"), {"text": prompt}], cfg, model, timeout=90)
            preds.append(txt.strip())
            lats.append(ms)
        except Exception as e:
            print(f"  [{model}] ERROR at {i}: {e}", flush=True)
            preds.append("")
            lats.append(0.0)
        if (i + 1) % 10 == 0 or i == 0:
            print(f"  [{model}] {i+1}/{len(items)} ({lats[-1]:.0f}ms) -> {preds[-1][:45]}", flush=True)
    m = compute_metrics(refs, preds, "ar")
    m["avg_latency_ms"] = round(statistics.mean([x for x in lats if x > 0]), 1) if any(x > 0 for x in lats) else 0.0
    print(f"  >> {model}:", m, flush=True)
    return {"metrics": m, "preds": preds, "lats": lats}


def main() -> None:
    items = load_hf_samples(
        "johnlockejrr/KHATT_v1.0_dataset", "test", "text", 60, 42, ROOT / "datasets" / "ocr_ar", reverse_ar=True
    )
    refs = [it["gt"] for it in items]

    results = {}
    results["qari_ocr_2b"] = eval_qari(items, refs)
    results["gemma3_4b"] = eval_ollama_vision("gemma3:4b", items, refs)
    results["qwen2.5vl_7b_tuned"] = eval_ollama_vision("qwen2.5vl:7b", items, refs)

    summary = {k: v.get("metrics", v) for k, v in results.items()}
    (OUT_DIR / "arabic_ocr_comparison.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== LOCAL ARABIC OCR COMPARISON SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
