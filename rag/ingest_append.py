"""Incremental RAG indexer: appends STEM Learning Outcomes + remaining textbook chunks without redoing existing 17.5k embeddings.

- NEVER touches D:\\Saeed\\END.
- Excludes all Test Bank PDFs and German textbooks.
- Checkpoints atomically after STEM LOs and every 2,000 chunks so closing/restarting never loses progress.
"""
from __future__ import annotations

import argparse
import hashlib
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

from rag.ingest import DEFAULT_BOOKS, INDEX_DIR, MODEL_NAME, extract_chunks

LO_ROOT = Path(r"D:\Saeed\Materials\learning outcomes")

STEM_LO_BOOKS = [
    ("STEM LO - Physics", "STEM LO: Physics (G10-G12)", LO_ROOT / "Physics.pdf"),
    ("STEM LO - Physics", "STEM LO: Physics (G12 2021)", LO_ROOT / "Physics (G12) (2021).pdf"),
    ("STEM LO - Physics", "STEM LO: Physics Inventory", LO_ROOT / "Physics LOs and Inventory.pdf"),
    ("STEM LO - Chemistry", "STEM LO: Chemistry", LO_ROOT / "Chemistry.pdf"),
    ("STEM LO - Biology", "STEM LO: Biology", LO_ROOT / "Biology.pdf"),
    ("STEM LO - Math", "STEM LO: Mathematics", LO_ROOT / "Mathematics.pdf"),
    ("STEM LO - Math", "STEM LO: Math Inventory", LO_ROOT / "Mathematics LOs and Inventory.pdf"),
    ("STEM LO - Mechanics", "STEM LO: Mechanics", LO_ROOT / "Mechanics.pdf"),
    ("STEM LO - Earth Science", "STEM LO: Earth Science", LO_ROOT / "Earth Science.pdf"),
    ("STEM LO - CS", "STEM LO: Computer Science", LO_ROOT / "Computer Science.pdf"),
    ("STEM LO - Statistics", "STEM LO: Statistics", LO_ROOT / "Statistics.pdf"),
    ("STEM LO - Arabic", "STEM LO: Arabic (G12)", LO_ROOT / "Arabic (G12) (2020).pdf"),
    ("STEM LO - English", "STEM LO: English", LO_ROOT / "English.pdf"),
    ("STEM LO - General", "STEM G12 Inventory (2022-2024)", LO_ROOT / "STEM G12 Inventory (2022-2024).pdf"),
    ("STEM LO - General", "Topical Outlines of STEM Courses", LO_ROOT / "Topical Outlines of STEM Courses.pdf"),
    ("STEM LO - Capstone", "STEM LO: Capstone", LO_ROOT / "Capstone.pdf"),
]


def _chunk_sig(ch: dict) -> str:
    h = hashlib.md5(f"{ch['book']}|{ch['page']}|{ch['text'][:160]}".encode("utf-8")).hexdigest()
    return h


def save_atomic(chunks: list[dict], emb: np.ndarray, meta: dict) -> None:
    chunks_tmp = INDEX_DIR / "chunks.jsonl.tmp"
    emb_tmp = INDEX_DIR / "emb.tmp.npy"
    meta_tmp = INDEX_DIR / "meta.json.tmp"

    with chunks_tmp.open("w", encoding="utf-8") as f:
        for ch in chunks:
            f.write(json.dumps(ch, ensure_ascii=False) + "\n")
    np.save(emb_tmp, emb)
    meta["num_chunks"] = len(chunks)
    meta_tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    os.replace(chunks_tmp, INDEX_DIR / "chunks.jsonl")
    os.replace(emb_tmp, INDEX_DIR / "emb.npy")
    os.replace(meta_tmp, INDEX_DIR / "meta.json")
    print(f"[CHECKPOINT] Saved {len(chunks)} chunks & emb {emb.shape}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lo-only", action="store_true", help="Only append STEM Learning Outcomes")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--checkpoint-every", type=int, default=2000)
    args = ap.parse_args()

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
    print(f"[EXISTING] {len(existing_chunks)} chunks already indexed.", flush=True)

    # 1) Extract STEM Learning Outcomes FIRST (fast, high curriculum value)
    lo_chunks, lo_stats = extract_chunks(STEM_LO_BOOKS)
    new_lo = [ch for ch in lo_chunks if _chunk_sig(ch) not in seen]
    print(f"[NEW STEM LOs] {len(new_lo)} new chunks to append.", flush=True)

    # 2) Extract remaining textbook chunks (pages beyond the initial 3,500-chunk cap)
    new_tb: list[dict] = []
    tb_stats: list[dict] = []
    if not args.lo_only:
        tb_chunks, tb_stats = extract_chunks(DEFAULT_BOOKS)
        new_tb = [ch for ch in tb_chunks if _chunk_sig(ch) not in seen]
        print(f"[NEW REMAINING TEXTBOOKS] {len(new_tb)} new chunks to append.", flush=True)

    to_add = new_lo + new_tb
    if not to_add:
        print("Nothing new to index — already 100% up to date!", flush=True)
        return

    # Update book stats metadata cleanly (dedupe by book name)
    by_book = {b["book"]: b for b in meta.get("books", [])}
    for st in lo_stats + tb_stats:
        by_book[st["book"]] = st
    meta["books"] = list(by_book.values())

    print(f"Loading embedding model: {MODEL_NAME} ...", flush=True)
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL_NAME)
    bs = args.batch_size
    n_add = len(to_add)
    t_start = time.perf_counter()

    buf_chunks: list[dict] = []
    buf_vecs: list[np.ndarray] = []
    next_id = len(existing_chunks)

    for i in range(0, n_add, bs):
        batch = to_add[i : i + bs]
        texts = [f"passage: {ch['text']}" for ch in batch]
        vecs = model.encode(texts, batch_size=bs, normalize_embeddings=True, show_progress_bar=False).astype(np.float16)
        for ch in batch:
            ch["id"] = next_id
            next_id += 1
        buf_chunks.extend(batch)
        buf_vecs.append(vecs)

        done = i + len(batch)
        if done % (bs * 8) == 0 or done == n_add:
            elapsed = time.perf_counter() - t_start
            rate = done / max(elapsed, 0.001)
            eta = (n_add - done) / max(rate, 0.001)
            print(f"[APPEND] {done}/{n_add} ({100.0 * done / n_add:.1f}%) | {rate:.1f} chunks/s | ETA {eta:.0f}s", flush=True)

        # Checkpoint right after finishing LOs OR every checkpoint_every chunks
        hit_lo_boundary = (len(new_lo) > 0) and (i < len(new_lo) <= done)
        if hit_lo_boundary or len(buf_chunks) >= args.checkpoint_every or done == n_add:
            existing_chunks.extend(buf_chunks)
            existing_emb = np.vstack([existing_emb, *buf_vecs]) if len(existing_emb) else np.vstack(buf_vecs)
            buf_chunks.clear()
            buf_vecs.clear()
            save_atomic(existing_chunks, existing_emb, meta)

    print(f"ALL DONE! Total indexed chunks: {len(existing_chunks)}", flush=True)


if __name__ == "__main__":
    main()
