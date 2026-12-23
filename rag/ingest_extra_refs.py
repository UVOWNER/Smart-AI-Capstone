"""Append any extra reference PDFs placed in `<project>/extra_refs/` into `indexes/` (auto-uses CUDA GPU if available).

Run on the RTX 3050 laptop after installing PyTorch CUDA:
    .\.venv\Scripts\python.exe rag\ingest_extra_refs.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "hf"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", str(ROOT / "cache" / "hf" / "st"))

import numpy as np
import torch

from rag.ingest import INDEX_DIR, MODEL_NAME, extract_chunks
from rag.ingest_append import _chunk_sig, save_atomic

EXTRA_DIR = ROOT / "extra_refs"

# Map filename keywords -> (subject, clean title)
KNOWN_MAP = [
    ("engineering mechanics", "Mechanics", "Hibbeler Engineering Mechanics 14th"),
    ("serway", "Physics", "Serway Physics for Scientists 10th"),
    ("spivak", "Math", "Spivak Calculus"),
    ("bostock", "Math", "Bostock & Chandler A-Level Math"),
]


def _classify(pdf_path: Path) -> tuple[str, str]:
    low = pdf_path.name.lower()
    for kw, subj, title in KNOWN_MAP:
        if kw in low:
            return subj, title
    return "Reference", pdf_path.stem


def main() -> None:
    if not EXTRA_DIR.exists():
        print(f"No extra_refs directory found at {EXTRA_DIR}")
        return
    pdfs = sorted(EXTRA_DIR.glob("*.pdf"))
    if not pdfs:
        print(f"No PDFs found in {EXTRA_DIR}")
        return

    books = [(*_classify(p), p) for p in pdfs]
    print(f"Found {len(books)} extra reference PDFs:", [b[1] for b in books], flush=True)

    chunks_path = INDEX_DIR / "chunks.jsonl"
    emb_path = INDEX_DIR / "emb.npy"
    meta_path = INDEX_DIR / "meta.json"

    existing_chunks: list[dict] = []
    if chunks_path.exists() and emb_path.exists():
        with chunks_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    existing_chunks.append(json.loads(line))
        existing_emb = np.load(emb_path).astype(np.float16)
        n_sync = min(len(existing_chunks), int(existing_emb.shape[0]))
        existing_chunks = existing_chunks[:n_sync]
        existing_emb = existing_emb[:n_sync]
    else:
        existing_emb = np.zeros((0, 384), dtype=np.float16)

    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {"model": MODEL_NAME, "books": []}
    seen = {_chunk_sig(ch) for ch in existing_chunks}

    raw_chunks, stats = extract_chunks(books)
    to_add = [ch for ch in raw_chunks if _chunk_sig(ch) not in seen]
    print(f"[EXTRA REFS] {len(to_add)} new chunks to append (existing: {len(existing_chunks)})", flush=True)
    if not to_add:
        print("All extra references are already indexed!", flush=True)
        return

    by_book = {b["book"]: b for b in meta.get("books", [])}
    for st in stats:
        by_book[st["book"]] = st
    meta["books"] = list(by_book.values())

    device = "cuda" if torch.cuda.is_available() else "cpu"
    bs = 128 if device == "cuda" else 64
    print(f"Embedding on device={device} (batch_size={bs}) ...", flush=True)

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL_NAME, device=device)
    t0 = time.perf_counter()
    texts = [f"passage: {ch['text']}" for ch in to_add]
    vecs = model.encode(texts, batch_size=bs, normalize_embeddings=True, show_progress_bar=True).astype(np.float16)

    next_id = len(existing_chunks)
    for ch in to_add:
        ch["id"] = next_id
        next_id += 1

    existing_chunks.extend(to_add)
    existing_emb = np.vstack([existing_emb, vecs]) if len(existing_emb) else vecs
    save_atomic(existing_chunks, existing_emb, meta)
    print(f"DONE in {time.perf_counter() - t0:.1f}s! Total indexed chunks: {len(existing_chunks)}", flush=True)


if __name__ == "__main__":
    main()
