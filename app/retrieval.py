import math
import os
import re
from typing import Any

import chromadb
import numpy as np

CHROMA_DIR = "chroma_store"
COLLECTION_NAME = "help_center"
EMBED_MODEL_NAME = os.getenv("SUPPORT_EMBED_MODEL", "all-MiniLM-L6-v2")
CROSS_ENCODER_MODEL_NAME = os.getenv(
    "SUPPORT_CROSS_ENCODER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

_embed_model = None
_cross_encoder = None
_collection = None


def tokenize_alnum(text: str) -> list[str]:
    """Alphanumeric lowercase tokenizer so codes like ZPOL-GC-04 split into ['zpol', 'gc', '04']."""
    return re.findall(r"[a-z0-9]+", text.lower())


def get_collection():
    global _collection
    if _collection is None:
        client = chromadb.PersistentClient(path=CHROMA_DIR)
        _collection = client.get_collection(name=COLLECTION_NAME)
    return _collection


def _get_embed_model():
    global _embed_model
    if _embed_model is None:
        from sentence_transformers import SentenceTransformer

        _embed_model = SentenceTransformer(EMBED_MODEL_NAME)
    return _embed_model


def _get_cross_encoder():
    global _cross_encoder
    if _cross_encoder is None:
        from sentence_transformers import CrossEncoder

        _cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL_NAME)
    return _cross_encoder


class SimpleBM25:
    """Self-contained Okapi BM25 implementation using alphanumeric tokenization."""

    def __init__(self, doc_ids: list[str], documents: list[str], k1: float = 1.5, b: float = 0.75):
        self.doc_ids = doc_ids
        self.documents = documents
        self.k1 = k1
        self.b = b
        self.tokenized_docs = [tokenize_alnum(doc) for doc in documents]
        self.doc_lens = [len(toks) for toks in self.tokenized_docs]
        self.n_docs = len(documents)
        self.avgdl = sum(self.doc_lens) / self.n_docs if self.n_docs > 0 else 1.0

        df: dict[str, int] = {}
        self.tf: list[dict[str, int]] = []
        for toks in self.tokenized_docs:
            counts: dict[str, int] = {}
            for tok in toks:
                counts[tok] = counts.get(tok, 0) + 1
            self.tf.append(counts)
            for tok in counts:
                df[tok] = df.get(tok, 0) + 1

        # Standard IDF with floor at 0
        self.idf: dict[str, float] = {}
        for term, freq in df.items():
            score = math.log((self.n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            self.idf[term] = max(0.0, score)

    def search(self, query: str, top_k: int = 10) -> list[dict[str, Any]]:
        q_tokens = tokenize_alnum(query)
        scored: list[tuple[int, float]] = []

        for idx in range(self.n_docs):
            tf_map = self.tf[idx]
            dl = self.doc_lens[idx]
            norm = self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
            score = 0.0
            for tok in q_tokens:
                f = tf_map.get(tok, 0)
                if f > 0:
                    idf_val = self.idf.get(tok, 0.0)
                    score += idf_val * ((f * (self.k1 + 1.0)) / (f + norm))
            # Filter out documents with score <= 0 as required
            if score > 0.0:
                scored.append((idx, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        results = []
        for rank, (idx, score) in enumerate(scored[:top_k], start=1):
            results.append(
                {
                    "rank": rank,
                    "doc_id": self.doc_ids[idx],
                    "text": self.documents[idx],
                    "score": float(score),
                }
            )
        return results


def load_all_corpus_docs() -> tuple[list[str], list[str]]:
    col = get_collection()
    data = col.get(include=["documents"])
    # Preserve deterministic order sorted by doc_id
    pairs = sorted(zip(data["ids"], data["documents"]), key=lambda x: x[0])
    return [p[0] for p in pairs], [p[1] for p in pairs]


def retrieve_dense(query: str, top_k: int = 10) -> list[dict[str, Any]]:
    col = get_collection()
    emb_model = _get_embed_model()
    q_emb = emb_model.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0].tolist()

    res = col.query(
        query_embeddings=[q_emb],
        n_results=min(top_k, col.count()),
        include=["documents", "distances"],
    )
    out = []
    for rank, (doc_id, doc_text, dist) in enumerate(
        zip(res["ids"][0], res["documents"][0], res["distances"][0]), start=1
    ):
        sim = 1.0 - float(dist)
        out.append(
            {
                "rank": rank,
                "doc_id": doc_id,
                "text": doc_text,
                "score": sim,
                "similarity": sim,
            }
        )
    return out


def retrieve_bm25(query: str, top_k: int = 10, bm25_index: SimpleBM25 | None = None) -> list[dict[str, Any]]:
    if bm25_index is None:
        doc_ids, docs = load_all_corpus_docs()
        bm25_index = SimpleBM25(doc_ids, docs)
    return bm25_index.search(query, top_k=top_k)


def retrieve_hybrid_rrf(
    query: str,
    top_k: int = 10,
    rrf_k: int = 60,
    bm25_index: SimpleBM25 | None = None,
) -> list[dict[str, Any]]:
    dense_hits = retrieve_dense(query, top_k=10)
    bm25_hits = retrieve_bm25(query, top_k=10, bm25_index=bm25_index)

    doc_text_map: dict[str, str] = {}
    rrf_scores: dict[str, float] = {}

    for h in dense_hits:
        did = h["doc_id"]
        doc_text_map[did] = h["text"]
        rrf_scores[did] = rrf_scores.get(did, 0.0) + 1.0 / (rrf_k + h["rank"])

    for h in bm25_hits:
        did = h["doc_id"]
        doc_text_map[did] = h["text"]
        rrf_scores[did] = rrf_scores.get(did, 0.0) + 1.0 / (rrf_k + h["rank"])

    ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return [
        {
            "rank": rank,
            "doc_id": did,
            "text": doc_text_map[did],
            "score": float(score),
        }
        for rank, (did, score) in enumerate(ranked, start=1)
    ]


def retrieve_reranked(
    query: str,
    top_k: int = 10,
    bm25_index: SimpleBM25 | None = None,
) -> list[dict[str, Any]]:
    hybrid_candidates = retrieve_hybrid_rrf(query, top_k=10, bm25_index=bm25_index)
    if not hybrid_candidates:
        return []

    ce = _get_cross_encoder()
    pairs = [(query, cand["text"]) for cand in hybrid_candidates]
    ce_scores = ce.predict(pairs)

    rescored = []
    for cand, ce_score in zip(hybrid_candidates, ce_scores):
        rescored.append(
            {
                "doc_id": cand["doc_id"],
                "text": cand["text"],
                "score": float(ce_score),
                "rrf_score": cand["score"],
            }
        )

    rescored.sort(key=lambda x: x["score"], reverse=True)
    for rank, item in enumerate(rescored[:top_k], start=1):
        item["rank"] = rank
    return rescored[:top_k]