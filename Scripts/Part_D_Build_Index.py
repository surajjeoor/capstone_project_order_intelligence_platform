import json
import os
import shutil
import sys
from pathlib import Path

import chromadb
import numpy as np

# Ensure repository root is on sys.path even without PYTHONPATH=.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

CHROMA_DIR = "chroma_store"
COLLECTION_NAME = "help_center"
EMBED_MODEL_NAME = os.getenv("SUPPORT_EMBED_MODEL", "all-MiniLM-L6-v2")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
HELP_CENTER_PATH=PROJECT_ROOT / "data" /"data_sources"/ "help_center.json"


def recursive_character_split(text: str, chunk_size: int = 300, chunk_overlap: int = 0) -> list[str]:
    """
    Lightweight recursive character splitter matching RecursiveCharacterTextSplitter(chunk_size=300).
    Splits on ['\\n\\n', '\\n', '. ', ' ', ''] only when len(text) > chunk_size.
    """
    if len(text) <= chunk_size:
        return [text]

    separators = ["\n\n", "\n", ". ", " ", ""]
    for sep in separators:
        if sep == "":
            return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size - chunk_overlap)]
        if sep in text:
            parts = text.split(sep)
            chunks, current = [], ""
            for part in parts:
                candidate = f"{current}{sep}{part}" if current else part
                if len(candidate) <= chunk_size:
                    current = candidate
                else:
                    if current:
                        chunks.append(current)
                    current = part
            if current:
                chunks.append(current)
            return chunks
    return [text]


def embed_texts(texts: list[str]) -> np.ndarray:
    """Embeds texts with SentenceTransformer using normalized embeddings."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(EMBED_MODEL_NAME)
    embeddings = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
    return embeddings.astype(np.float32)


def main():
    help_path = Path(HELP_CENTER_PATH)
    docs = json.loads(help_path.read_text(encoding="utf-8"))

    doc_ids = [d["doc_id"] for d in docs]
    raw_texts = [d["text"] for d in docs]
    indexed_texts = [f"{d['doc_id']}: {d['text']}" for d in docs]
    metadatas = [{"category": d["doc_id"].split("-")[1], "doc_id": d["doc_id"]} for d in docs]

    # 1. Measure maximum lengths & verify recursive character splitter (chunk_size=300)
    max_raw_len = max(len(t) for t in raw_texts)
    max_indexed_len = max(len(t) for t in indexed_texts)

    raw_chunks = [c for t in raw_texts for c in recursive_character_split(t, chunk_size=300)]
    indexed_chunks = [c for t in indexed_texts for c in recursive_character_split(t, chunk_size=300)]

    assert len(raw_chunks) == len(docs) == 18, f"Expected 18 raw chunks, got {len(raw_chunks)}"
    assert len(indexed_chunks) == len(docs) == 18, f"Expected 18 indexed chunks, got {len(indexed_chunks)}"

    print("=== Chunking & Length Verification ===")
    print(f"Total documents: {len(docs)}")
    print(f"Max policy text length (raw): {max_raw_len} chars")
    print(f"Max indexed string length ('<doc_id>: <text>'): {max_indexed_len} chars")
    print(f"Chunks after recursive split (chunk_size=300): raw={len(raw_chunks)}, indexed={len(indexed_chunks)} (1 doc = 1 chunk)")

    # 2. Generate normalized embeddings and run vector assertions
    embeddings = embed_texts(indexed_texts)
    expected_dim = 384
    assert embeddings.shape == (len(docs), expected_dim), (
        f"Expected shape ({len(docs)}, {expected_dim}), got {embeddings.shape}"
    )
    norms = np.linalg.norm(embeddings, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-6), f"Vectors not unit-normalized: norms={norms}"

    print("\n=== Embedding Assertions Passed ===")
    print(f"Embedding model: {EMBED_MODEL_NAME}")
    print(f"Embedding shape: {embeddings.shape} | Max norm deviation from 1.0: {np.max(np.abs(norms - 1.0)):.2e}")

    # 3. Rebuild persisted ChromaDB collection cleanly with cosine distance space
    if os.path.exists(CHROMA_DIR):
        shutil.rmtree(CHROMA_DIR)

    client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    collection.add(
        ids=doc_ids,
        documents=indexed_texts,
        embeddings=embeddings.tolist(),
        metadatas=metadatas,
    )

    count = collection.count()
    assert count == 18, f"Expected Chroma collection count 18, got {count}"
    print(f"\n=== ChromaDB Collection Built ===")
    print(f"Persisted path: {CHROMA_DIR}/ | Collection: '{COLLECTION_NAME}' | Space: cosine | Count: {count}")

    # 4. Demonstrate metadata-filtered query (refund policies only: category == 'RF')
    sample_query = "How long does it take to get my money back if the restaurant hasn't accepted yet?"
    query_emb = embed_texts([sample_query])[0].tolist()

    results = collection.query(
        query_embeddings=[query_emb],
        n_results=3,
        where={"category": "RF"},
        include=["documents", "metadatas", "distances"],
    )

    print("\n=== Metadata-Filtered Query Demo (where={'category': 'RF'}) ===")
    print(f"Query: \"{sample_query}\"")
    for rank, (doc_id, doc_text, meta, dist) in enumerate(
        zip(
            results["ids"][0],
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ),
        start=1,
    ):
        sim = 1.0 - dist
        print(f"  {rank}. [{doc_id}] (category={meta['category']}, cosine_sim={sim:.4f}, dist={dist:.4f}) -> {doc_text}")


if __name__ == "__main__":
    main()