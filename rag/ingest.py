"""Ingest English reference textbooks into a hybrid vector + BM25 index.

- Skips German textbooks, duplicate editions, and ALL Test Bank PDFs (held out for eval).
- Checks that each PDF has extractable text (skips scanned-only PDFs).
- Uses intfloat/multilingual-e5-small on CPU with HF_HOME inside the project cache.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "hf"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", str(ROOT / "cache" / "hf" / "st"))

import pymupdf as fitz
import numpy as np

REF_ROOT = Path(r"D:\Saeed\Materials\Refrences")
INDEX_DIR = ROOT / "indexes"
MODEL_NAME = "intfloat/multilingual-e5-small"

# Primary clean English textbooks (one copy per series; no Test Banks, no German)
DEFAULT_BOOKS = [
    ("Physics", "Serway College Physics 11th", REF_ROOT / "Physics" / "Serway" / "Serway College Physics 11th.pdf"),
    ("Physics", "Giancoli Physics 7th Ed", REF_ROOT / "Physics" / "Giancoli" / "Giancoli - Physics (principles) (7th Ed).pdf"),
    ("Physics", "Halliday Fundamentals 12th", REF_ROOT / "Physics" / "Haliday" / "Halliday 12th edition.pdf"),
    ("Chemistry", "Zumdahl Chemistry 11th", REF_ROOT / "Chemistry" / "Zumdahl 11th E.pdf"),
    ("Math", "Stewart Calculus 9th", REF_ROOT / "Math" / "James Stewart Calculus" / "James Stewart 9th Edition.pdf"),
]

CHUNK_CHARS = 900
CHUNK_OVERLAP = 150
MIN_CHUNK_CHARS = 120


def clean_text(text: str) -> str:
    # Remove soft hyphens, normalize whitespace while keeping paragraph breaks lightly
    text = text.replace("\u00ad", "").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def has_text_layer(doc: fitz.Document, sample_pages: int = 20) -> tuple[bool, float]:
    n = len(doc)
    if n == 0:
        return False, 0.0
    step = max(1, n // sample_pages)
    indices = list(range(0, n, step))[:sample_pages]
    non_empty = 0
    total_chars = 0
    for i in indices:
        txt = doc[i].get_text("text").strip()
        if len(txt) >= 100:
            non_empty += 1
        total_chars += len(txt)
    avg = total_chars / len(indices)
    return (non_empty >= max(3, len(indices) // 3)), avg


def chunk_page(text: str, chunk_size: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP) -> list[str]:
    if len(text) <= chunk_size:
        return [text] if len(text) >= MIN_CHUNK_CHARS else []
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(n, start + chunk_size)
        if end < n:
            # Prefer breaking on whitespace or newline
            bp = text.rfind("\n", start + chunk_size // 2, end)
            if bp == -1:
                bp = text.rfind(". ", start + chunk_size // 2, end)
                if bp != -1:
                    bp += 1
            if bp == -1:
                bp = text.rfind(" ", start + chunk_size // 2, end)
            if bp != -1 and bp > start:
                end = bp
        piece = text[start:end].strip()
        if len(piece) >= MIN_CHUNK_CHARS:
            chunks.append(piece)
        if end >= n:
            break
        start = max(start + 1, end - overlap)
    return chunks


def extract_chunks(
    books: list[tuple[str, str, Path]],
    max_pages_per_book: int | None = None,
    *, dehyphenate: bool = False,
) -> tuple[list[dict], list[dict]]:
    all_chunks: list[dict] = []
    book_stats: list[dict] = []
    cid = 0

    for subject, title, pdf_path in books:
        if "test bank" in title.lower() or "test_bank" in pdf_path.name.lower() or "test bank" in pdf_path.name.lower():
            print(f"[SKIP test bank] {title}", flush=True)
            continue
        if not pdf_path.exists():
            print(f"[MISSING] {pdf_path}", flush=True)
            continue

        t0 = time.perf_counter()
        doc = fitz.open(pdf_path)
        ok, avg_chars = has_text_layer(doc)
        total_pages = len(doc)
        if not ok:
            print(f"[SKIP scanned/no-text] {title}: {total_pages} pages, avg {avg_chars:.0f} chars", flush=True)
            book_stats.append(
                {"subject": subject, "book": title, "path": str(pdf_path), "pages": total_pages, "status": "skipped_no_text", "avg_chars": round(avg_chars, 1)}
            )
            doc.close()
            continue

        limit = min(total_pages, max_pages_per_book) if max_pages_per_book else total_pages
        book_chunks = 0
        flags = fitz.TEXTFLAGS_TEXT | (fitz.TEXT_DEHYPHENATE if dehyphenate else 0)
        for pno in range(limit):
            raw = doc[pno].get_text("text", flags=flags)
            txt = clean_text(raw)
            if len(txt) < MIN_CHUNK_CHARS:
                continue
            for piece in chunk_page(txt):
                all_chunks.append(
                    {
                        "id": cid,
                        "subject": subject,
                        "book": title,
                        "page": pno + 1,
                        "text": piece,
                    }
                )
                cid += 1
                book_chunks += 1
        doc.close()
        dt = time.perf_counter() - t0
        print(f"[EXTRACTED] {title}: {limit}/{total_pages} pages -> {book_chunks} chunks ({dt:.1f}s, avg {avg_chars:.0f} chars/page)", flush=True)
        book_stats.append(
            {
                "subject": subject,
                "book": title,
                "path": str(pdf_path),
                "pages_total": total_pages,
                "pages_indexed": limit,
                "chunks": book_chunks,
                "avg_chars_per_sample_page": round(avg_chars, 1),
                "status": "indexed",
            }
        )
    return all_chunks, book_stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-only", action="store_true", help="Only inspect PDFs and chunk counts, do not embed")
    parser.add_argument("--max-pages", type=int, default=None, help="Optional cap on pages per book")
    parser.add_argument("--max-chunks-per-book", type=int, default=None, help="Optional cap on chunks per book")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--stride", type=int, default=1, help="Embed every N-th chunk (debug)")
    args = parser.parse_args()

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    chunks, book_stats = extract_chunks(DEFAULT_BOOKS, max_pages_per_book=args.max_pages)

    if args.max_chunks_per_book:
        kept = []
        counts: dict[str, int] = {}
        for ch in chunks:
            b = ch["book"]
            if counts.get(b, 0) < args.max_chunks_per_book:
                counts[b] = counts.get(b, 0) + 1
                ch["id"] = len(kept)
                kept.append(ch)
        chunks = kept

    if args.stride > 1:
        chunks = chunks[:: args.stride]
        for i, ch in enumerate(chunks):
            ch["id"] = i

    print(f"TOTAL chunks prepared: {len(chunks)}", flush=True)
    if args.check_only:
        print(json.dumps(book_stats, indent=2), flush=True)
        return

    if not chunks:
        raise RuntimeError("No chunks extracted!")

    # Write chunks immediately before embedding
    chunks_path = INDEX_DIR / "chunks.jsonl"
    with chunks_path.open("w", encoding="utf-8") as f:
        for ch in chunks:
            f.write(json.dumps(ch, ensure_ascii=False) + "\n")

    print(f"Loading embedding model: {MODEL_NAME} ...", flush=True)
    from sentence_transformers import SentenceTransformer

    t0 = time.perf_counter()
    model = SentenceTransformer(MODEL_NAME)
    print(f"Model loaded in {time.perf_counter() - t0:.1f}s", flush=True)

    n = len(chunks)
    dim = model.get_sentence_embedding_dimension()
    emb_path = INDEX_DIR / "emb.npy"
    emb = np.zeros((n, dim), dtype=np.float16)

    t_start = time.perf_counter()
    bs = args.batch_size
    for i in range(0, n, bs):
        batch_texts = [f"passage: {ch['text']}" for ch in chunks[i : i + bs]]
        vecs = model.encode(
            batch_texts,
            batch_size=bs,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        emb[i : i + len(vecs)] = vecs.astype(np.float16)
        done = i + len(vecs)
        if done % (bs * 10) == 0 or done == n:
            elapsed = time.perf_counter() - t_start
            rate = done / max(elapsed, 0.001)
            eta = (n - done) / max(rate, 0.001)
            print(f"[EMBED] {done}/{n} ({100.0 * done / n:.1f}%) | {rate:.1f} chunks/s | elapsed {elapsed:.0f}s | ETA {eta:.0f}s", flush=True)

    np.save(emb_path, emb)
    meta = {
        "model": MODEL_NAME,
        "num_chunks": n,
        "dim": int(dim),
        "chunk_chars": CHUNK_CHARS,
        "chunk_overlap": CHUNK_OVERLAP,
        "books": book_stats,
        "embed_seconds": round(time.perf_counter() - t_start, 1),
    }
    (INDEX_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"DONE! Saved {emb_path} ({emb.shape}) and {chunks_path}", flush=True)


if __name__ == "__main__":
    main()
