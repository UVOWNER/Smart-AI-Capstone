"""Offline, repeatable addition of the local Campbell Biology textbook to the exhibition index.

Run with the exhibition Python: python -B rag/add_campbell.py
Then use launcher.py --reload if the supervisor is running. An exact copy of the
previous index remains in runtime/index-history. No source PDF is copied.
"""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import launcher

launcher.prepare()
import numpy as np
from rag.ingest import INDEX_DIR, MODEL_NAME, CHUNK_CHARS, CHUNK_OVERLAP, extract_chunks

FOLDER = Path(r'D:\Materials\Refrences\Biology')
TITLE = 'Campbell Biology, 12th Edition'
FILES = ('chunks.jsonl', 'emb.npy', 'meta.json')


def digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda: f.read(1024 * 1024), b''):
            sha.update(data)
    return sha.hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load_index(path):
    meta = json.loads((path / 'meta.json').read_bytes())
    require((meta['model'], meta['chunk_chars'], meta['chunk_overlap']) ==
            (MODEL_NAME, CHUNK_CHARS, CHUNK_OVERLAP), 'Index settings differ from the configured encoder or chunking.')
    vecs = np.load(path / 'emb.npy', allow_pickle=False)
    require(vecs.shape == (meta['num_chunks'], meta['dim']) and vecs.dtype == np.float16,
            'Unexpected embedding shape or type.')
    with (path / 'chunks.jsonl').open('rb') as f:
        n = 0
        campbell = 0
        for line in f:
            obj = json.loads(line)
            require(obj['id'] == n and obj['text'].strip(), 'Bad passage or non-contiguous IDs.')
            if 'campbell biology' in obj['book'].casefold():
                campbell += 1
            n += 1
    require(n == len(vecs) and np.isfinite(vecs).all(), 'Invalid or misaligned embeddings.')
    return meta, vecs, campbell


def encode(rows):
    import torch
    from sentence_transformers import SentenceTransformer
    device = 'cuda' if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > 2500 * 1024**2 else 'cpu'
    print('Offline embedding:', MODEL_NAME, device, flush=True)
    model = SentenceTransformer(MODEL_NAME, device=device, local_files_only=True)
    if device == 'cuda':
        torch.set_float32_matmul_precision('high')
    embeddings = model.encode(['passage: ' + row['text'] for row in rows], batch_size=32,
                              normalize_embeddings=True, show_progress_bar=False).astype(np.float16)
    require(np.allclose(np.linalg.norm(embeddings.astype(np.float32), axis=1), 1, atol=.005),
            'A new embedding is invalid.')
    return embeddings


def main():
    matches = [p for p in FOLDER.glob('Campbell Biology, 12th Edition by Lisa A. Urry*.pdf')
               if 'test' not in p.name.casefold() and 'notes' not in p.name.casefold()]
    require(len(matches) == 1, 'Expected exactly one Campbell Biology 12th Edition textbook PDF.')
    book = matches[0]
    sha = digest(book)
    before = {name: digest(INDEX_DIR / name) for name in FILES}
    meta, existing, count = load_index(INDEX_DIR)
    previous = [b for b in meta['books'] if 'campbell biology' in b['book'].casefold()]
    if count or previous:
        require(len(previous) == 1 and previous[0].get('pdf_sha256') == sha and
                previous[0]['chunks'] == count and count > 0, 'A different or incomplete Campbell entry already exists.')
        print(f'{TITLE} already indexed ({count:,} passages). No changes.')
        return
    rows, books = extract_chunks([('Biology', TITLE, book)], dehyphenate=True)
    require(rows and books[0]['status'] == 'indexed', 'No searchable text found.')
    pages = {row['page'] for row in rows}
    require(len(pages) > .9 * books[0]['pages_total'], 'Too few PDF pages have searchable text.')
    for i, obj in enumerate(rows, start=len(existing)):
        obj['id'] = i
    start = time.perf_counter()
    added = encode(rows)
    books[0].update(pdf_sha256=sha, pages_with_passages=len(pages), page_numbering='PDF, 1-based',
                    embed_seconds=round(time.perf_counter() - start, 2))
    meta['books'].extend(books)
    meta['num_chunks'] = len(existing) + len(rows)
    history = ROOT / 'runtime/index-history'
    history.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(dir=history, prefix='campbell-'))
    stage = run / 'candidate'
    stage.mkdir()
    old = (INDEX_DIR / 'chunks.jsonl').read_bytes()
    with (stage / 'chunks.jsonl').open('wb') as f:
        f.write(old)
        if not old.endswith(b'\n'):
            f.write(b'\n')
        for row in rows:
            f.write((json.dumps(row, ensure_ascii=False) + '\n').encode('utf-8'))
    np.save(stage / 'emb.npy', np.vstack((existing, added)))
    (stage / 'meta.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    checked, vectors, new_count = load_index(stage)
    require(new_count == len(rows) and checked == meta and
            np.array_equal(vectors[:len(existing)], existing) and np.array_equal(vectors[len(existing):], added)
            and (stage / 'chunks.jsonl').read_bytes().startswith(old), 'Staged index failed validation.')
    require(digest(book) == sha and all(digest(INDEX_DIR / name) == before[name] for name in FILES),
            'Source or live index changed during import.')
    (run / 'verification.json').write_text(json.dumps({'before': before, 'after': {k: digest(stage / k) for k in FILES},
        'source': books[0], 'previous_rows': len(existing), 'total_rows': len(vectors)}, indent=2), encoding='utf-8')
    backup = run / 'previous'
    INDEX_DIR.rename(backup)
    try:
        stage.rename(INDEX_DIR)
    except BaseException:
        backup.rename(INDEX_DIR)
        raise
    print(f'Added {len(rows):,} passages from {len(pages):,} PDF pages. Total {len(vectors):,}. Previous index: {backup}')


if __name__ == '__main__':
    main()
