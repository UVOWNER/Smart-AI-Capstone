"""Dedicated Local Edge GPU Arabic OCR Engine powered by Qari-OCR-v0.3-VL-2B-Instruct (PyTorch CUDA).

Runs 100% offline on RTX 3050 6GB (~4.5 GB VRAM in fp16), with all weights strictly stored in D:\smart-study-ai\cache\hf.
Automatically frees Ollama GPU VRAM before loading if needed, and supports clean unload after batch runs.
"""
from __future__ import annotations

import gc
import io
import os
import re
import threading
import time
from pathlib import Path
from typing import Optional

from PIL import Image, ImageOps

_HTML_TAG_RE = re.compile(r"<[^>]+>")

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "hf"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

REPO_ID = "NAMAA-Space/Qari-OCR-v0.3-VL-2B-Instruct"
LOCAL_MODEL_DIR = Path(os.environ["HF_HOME"]) / "qari-ocr-v0.3"
ARABIC_PROMPT = (
    "Below is the image of one page of a document, as well as some raw textual content "
    "that was previously extracted for it. Just return the plain text representation of "
    "this document as if you were reading it naturally. Do not hallucinate."
)

_lock = threading.Lock()
_model = None
_processor = None
_device = None


def _model_source() -> str:
    if (LOCAL_MODEL_DIR / "config.json").exists() and (
        (LOCAL_MODEL_DIR / "model.safetensors").exists() or any(LOCAL_MODEL_DIR.glob("model-*.safetensors"))
    ):
        return str(LOCAL_MODEL_DIR)
    return REPO_ID


def preprocess_arabic_image(img: Image.Image, min_height: int = 96) -> Image.Image:
    """Upscale tiny single-line scans & add clean white padding for higher Arabic handwriting accuracy."""
    img = img.convert("RGB")
    w, h = img.size
    if h < min_height:
        scale = min_height / max(1, h)
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
    # Add clean white border so edge strokes/diacritics aren't clipped by ViT patches
    img = ImageOps.expand(img, border=24, fill="white")
    # Cap huge photos to fit 6GB VRAM comfortably
    max_side = 1280
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return img


def is_downloaded() -> bool:
    if (LOCAL_MODEL_DIR / "config.json").exists() and (
        (LOCAL_MODEL_DIR / "model.safetensors").exists() or any(LOCAL_MODEL_DIR.glob("model-*.safetensors"))
    ):
        return True
    cache_hub = Path(os.environ["HF_HOME"]) / "hub" / f"models--{REPO_ID.replace('/', '--')}"
    return cache_hub.exists()


def _unload_ollama_vram() -> None:
    """Ask Ollama to release GPU VRAM so Qari-OCR fits comfortably in 6 GB VRAM."""
    try:
        import requests
        base = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
        r = requests.get(f"{base}/api/ps", timeout=2)
        if r.ok:
            for m in r.json().get("models", []):
                name = m.get("name")
                if name:
                    requests.post(f"{base}/api/generate", json={"model": name, "keep_alive": 0}, timeout=5)
    except Exception:
        pass


def load_model():
    global _model, _processor, _device
    with _lock:
        if _model is not None:
            return _model, _processor, _device
        import torch
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

        _unload_ollama_vram()
        src = _model_source()
        _device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if _device == "cuda" else torch.float32
        _processor = AutoProcessor.from_pretrained(src)
        _model = Qwen2VLForConditionalGeneration.from_pretrained(
            src,
            dtype=dtype,
        ).to(_device)
        _model.eval()
        return _model, _processor, _device


def unload_model() -> None:
    global _model, _processor
    with _lock:
        if _model is not None:
            del _model
            del _processor
            _model = None
            _processor = None
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass


def recognize_arabic_bytes(image_bytes: bytes, max_new_tokens: int = 256) -> tuple[str, float]:
    """Run local GPU Arabic OCR on raw image bytes. Returns (text, latency_ms)."""
    import torch

    model, processor, device = load_model()
    t0 = time.perf_counter()
    img = preprocess_arabic_image(Image.open(io.BytesIO(image_bytes)))

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": ARABIC_PROMPT},
            ],
        }
    ]
    prompt_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[prompt_text], images=[img], padding=True, return_tensors="pt")
    if device == "cuda":
        inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.15,
        )
    trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)]
    raw_text = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    # Qari-OCR v0.3 outputs semantic HTML tags (<p>, <b>, <i>, <h3>); strip tags for clean plain text
    text = re.sub(r"\s+", " ", _HTML_TAG_RE.sub(" ", raw_text)).strip()
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return text, latency_ms
