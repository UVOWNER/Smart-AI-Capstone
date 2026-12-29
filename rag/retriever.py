"""Hybrid dense (multilingual-e5-small) + BM25 retriever with RRF fusion and local Cross-Encoder reranking."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "hf"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", str(ROOT / "cache" / "hf" / "st"))

import numpy as np
from rank_bm25 import BM25Okapi

INDEX_DIR = ROOT / "indexes"
MODEL_NAME = "intfloat/multilingual-e5-small"
RERANKER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


class HybridRetriever:
    def __init__(self, index_dir: Path = INDEX_DIR) -> None:
        self.index_dir = index_dir
        self.chunks: list[dict[str, Any]] = []
        self.emb: np.ndarray | None = None
        self.bm25: BM25Okapi | None = None
        self.model = None
        self.reranker = None
        self.reranker_failed = False
        self.meta: dict[str, Any] = {}
        self.loaded = False

    def load(self) -> bool:
        chunks_path = self.index_dir / "chunks.jsonl"
        emb_path = self.index_dir / "emb.npy"
        meta_path = self.index_dir / "meta.json"
        if not (chunks_path.exists() and emb_path.exists()):
            self.loaded = False
            return False

        self.chunks = []
        with chunks_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.chunks.append(json.loads(line))

        self.emb = np.load(emb_path).astype(np.float32)
        # Guard against rare mismatched counts while incremental indexing runs
        n_sync = min(len(self.chunks), int(self.emb.shape[0]))
        self.chunks = self.chunks[:n_sync]
        self.emb = self.emb[:n_sync]

        norms = np.linalg.norm(self.emb, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.emb = self.emb / norms

        corpus_tokens = [tokenize(c["text"]) for c in self.chunks]
        self.bm25 = BM25Okapi(corpus_tokens)

        if meta_path.exists():
            self.meta = json.loads(meta_path.read_text(encoding="utf-8"))

        self.loaded = True
        return True

    def _embed_device(self) -> str:
        dev = os.getenv("RAG_DEVICE", "").strip()
        if dev:
            return dev
        # Keep 100% of 6 GB RTX 3050 VRAM free for Edge GPU LLMs/VLMs (e5-small + MiniLM rerank takes ~60 ms on CPU)
        return "cpu"

    @staticmethod
    def _has_cuda() -> bool:
        try:
            import torch
            return torch.cuda.is_available()
        except Exception:
            return False

    def _get_model(self):
        if self.model is None:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(MODEL_NAME, device=self._embed_device(), local_files_only=True)
        return self.model

    def _get_reranker(self):
        if self.reranker is None and not self.reranker_failed:
            try:
                from sentence_transformers import CrossEncoder
                self.reranker = CrossEncoder(RERANKER_NAME, device=self._embed_device(), local_files_only=True)
            except Exception as e:
                print(f"[reranker] unavailable ({e}); falling back to RRF order", flush=True)
                self.reranker_failed = True
        return self.reranker

    def search(
        self,
        query: str,
        top_k: int = 5,
        dense_k: int = 25,
        bm25_k: int = 25,
        rrf_k: int = 60,
        use_reranker: bool = True,
        rerank_pool: int = 15,
    ) -> list[dict[str, Any]]:
        if not self.loaded:
            if not self.load():
                raise RuntimeError("RAG index not found. Run rag/ingest.py first.")

        assert self.emb is not None and self.bm25 is not None
        n = len(self.chunks)
        if n == 0:
            return []

        # 1) Dense cosine retrieval
        model = self._get_model()
        q_emb = model.encode(
            [f"query: {query}"],
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0].astype(np.float32)
        dense_scores = self.emb @ q_emb
        d_k = min(dense_k, n)
        dense_idx = np.argpartition(-dense_scores, d_k - 1)[:d_k]
        dense_idx = dense_idx[np.argsort(-dense_scores[dense_idx])]

        # 2) BM25 lexical retrieval
        q_tok = tokenize(query)
        bm25_scores = self.bm25.get_scores(q_tok) if q_tok else np.zeros(n, dtype=np.float32)
        b_k = min(bm25_k, n)
        bm25_idx = np.argpartition(-bm25_scores, b_k - 1)[:b_k]
        bm25_idx = bm25_idx[np.argsort(-bm25_scores[bm25_idx])]

        # 3) Reciprocal Rank Fusion
        fused: dict[int, float] = {}
        for rank, idx in enumerate(dense_idx):
            fused[int(idx)] = fused.get(int(idx), 0.0) + 1.0 / (rrf_k + rank + 1)
        for rank, idx in enumerate(bm25_idx):
            if bm25_scores[idx] > 0:
                fused[int(idx)] = fused.get(int(idx), 0.0) + 1.0 / (rrf_k + rank + 1)

        pool_size = max(top_k, rerank_pool) if use_reranker else top_k
        ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)[:pool_size]

        candidates = []
        for idx, score in ranked:
            ch = self.chunks[idx]
            candidates.append(
                {
                    "id": ch["id"],
                    "book": ch["book"],
                    "subject": ch.get("subject", ""),
                    "page": ch["page"],
                    "text": ch["text"],
                    "dense_score": round(float(dense_scores[idx]), 4),
                    "bm25_score": round(float(bm25_scores[idx]), 4),
                    "rrf_score": round(float(score), 5),
                    "rerank_score": None,
                }
            )

        # 4) Local Cross-Encoder neural reranking
        if use_reranker and len(candidates) > 1:
            rr = self._get_reranker()
            if rr is not None:
                pairs = [(query, c["text"]) for c in candidates]
                rr_scores = rr.predict(pairs, show_progress_bar=False)
                for c, s in zip(candidates, rr_scores):
                    c["rerank_score"] = round(float(s), 4)
                candidates.sort(key=lambda c: c["rerank_score"], reverse=True)

        return candidates[:top_k]
