import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.retrieval import (
    SimpleBM25,
    load_all_corpus_docs,
    retrieve_bm25,
    retrieve_dense,
    retrieve_hybrid_rrf,
    retrieve_reranked,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GOLDEN_DATA = PROJECT_ROOT / "data" / "data_sources" / "golden_set.json"

def extract_relevant_ids(item: dict) -> set[str]:
    """Supports either 'expected_doc_id' (str) or 'relevant_doc_ids' (list/str) in golden_questions.json."""
    if "relevant_doc_ids" in item and item["relevant_doc_ids"]:
        val = item["relevant_doc_ids"]
        return {val} if isinstance(val, str) else set(val)
    for key in ("expected_doc_id", "doc_id", "target_doc_id"):
        if key in item and item[key]:
            val = item[key]
            return {val} if isinstance(val, str) else set(val)
    raise KeyError(f"Could not find expected doc ID field in golden question item: {item.keys()}")


def compute_metrics_for_query(ranked_ids: list[str], relevant_ids: set[str]) -> tuple[float, float, float]:
    # Hit@1: 1.0 if top-1 is relevant else 0.0
    hit1 = 1.0 if (len(ranked_ids) >= 1 and ranked_ids[0] in relevant_ids) else 0.0
    # Hit@3: 1.0 if any relevant doc appears in top-3 else 0.0
    hit3 = 1.0 if any(did in relevant_ids for did in ranked_ids[:3]) else 0.0
    # MRR@10: reciprocal rank of the first relevant doc in top-10 (0.0 if none)
    mrr10 = 0.0
    for rank, did in enumerate(ranked_ids[:10], start=1):
        if did in relevant_ids:
            mrr10 = 1.0 / rank
            break
    return hit1, hit3, mrr10


def main():
    golden_path = Path(GOLDEN_DATA)
    golden_items = json.loads(golden_path.read_text(encoding="utf-8"))
    assert len(golden_items) == 16, f"Expected 16 golden questions, got {len(golden_items)}"

    doc_ids, docs = load_all_corpus_docs()
    bm25_index = SimpleBM25(doc_ids, docs)

    retrievers = {
        "Dense": lambda q: retrieve_dense(q, top_k=10),
        "BM25": lambda q: retrieve_bm25(q, top_k=10, bm25_index=bm25_index),
        "Hybrid (RRF)": lambda q: retrieve_hybrid_rrf(q, top_k=10, bm25_index=bm25_index),
        "Cross-Encoder": lambda q: retrieve_reranked(q, top_k=10, bm25_index=bm25_index),
    }

    summary = {}
    per_question_traces = {name: [] for name in retrievers}

    for name, fn in retrievers.items():
        h1_list, h3_list, mrr_list = [], [], []
        for idx, item in enumerate(golden_items, start=1):
            qid = item.get("id", item.get("qid", f"Q{idx:02d}"))
            question = item["question"]
            rel_ids = extract_relevant_ids(item)

            hits = fn(question)
            ranked_ids = [h["doc_id"] for h in hits]
            h1, h3, mrr = compute_metrics_for_query(ranked_ids, rel_ids)

            h1_list.append(h1)
            h3_list.append(h3)
            mrr_list.append(mrr)
            per_question_traces[name].append(
                {
                    "qid": qid,
                    "question": question,
                    "relevant": sorted(rel_ids),
                    "top3": ranked_ids[:3],
                    "hit1": h1,
                    "hit3": h3,
                    "mrr10": mrr,
                }
            )

        summary[name] = {
            "hit1": sum(h1_list) / len(h1_list),
            "hit3": sum(h3_list) / len(h3_list),
            "mrr10": sum(mrr_list) / len(mrr_list),
        }

    print("=== Task 3: 4-Way Retrieval Comparison (16 Golden Questions) ===")
    print("| Retriever | Hit@1 | Hit@3 | MRR@10 |")
    print("| :--- | :---: | :---: | :---: |")
    for name in retrievers:
        s = summary[name]
        print(f"| {name} | {s['hit1']:.4f} | {s['hit3']:.4f} | {s['mrr10']:.4f} |")

    print("\n=== Per-Question Hit@3 Misses (Useful for Failure Analysis) ===")
    for name, rows in per_question_traces.items():
        misses = [r for r in rows if r["hit3"] == 0.0]
        print(f"\n[{name}] Hit@3 Misses ({len(misses)}/{len(rows)}):")
        for m in misses:
            print(
                f"  - {m['qid']}: expected={m['relevant']} | got_top3={m['top3']} | q=\"{m['question']}\""
            )


if __name__ == "__main__":
    main()