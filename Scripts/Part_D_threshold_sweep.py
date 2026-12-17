import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.retrieval import retrieve_dense

THRESHOLDS = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GOLDEN_DATA = PROJECT_ROOT / "data" / "data_sources" / "golden_set.json"
QUESTIONS_JSON= PROJECT_ROOT / "data" / "data_sources" / "oos_questions.json"


def main():
    golden = json.loads(Path(GOLDEN_DATA).read_text(encoding="utf-8"))
    oos = json.loads(Path(QUESTIONS_JSON).read_text(encoding="utf-8"))

    assert len(golden) == 16, f"Expected 16 golden questions, got {len(golden)}"
    assert len(oos) == 8, f"Expected 8 OOS questions, got {len(oos)}"

    # Pre-compute top-1 dense cosine similarity once per question
    golden_sims = []
    for item in golden:
        hits = retrieve_dense(item["question"], top_k=1)
        sim = hits[0]["similarity"] if hits else 0.0
        golden_sims.append((item.get("id", item.get("qid", "?")), item["question"], sim))

    oos_sims = []
    for item in oos:
        hits = retrieve_dense(item["question"], top_k=1)
        sim = hits[0]["similarity"] if hits else 0.0
        oos_sims.append((item["id"], item["type"], item["question"], sim))

    print("=== Top-1 Dense Cosine Similarities (OOS Questions) ===")
    for oid, otype, q, sim in oos_sims:
        print(f"  - {oid} ({otype}): sim={sim:.4f} | \"{q}\"")

    print("\n=== Task 4: Similarity Threshold Sweep (16 Golden + 8 OOS = 24 Total) ===")
    print("| Threshold | In-Scope Answered (/16) | Answer Rate | OOS Refused (/8) | Refusal Rate | Combined Correct (/24) | Combined Rate |")
    print("| :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    best_thresh = None
    best_combined = -1.0

    for t in THRESHOLDS:
        in_answered = sum(1 for _, _, sim in golden_sims if sim >= t)
        oos_refused = sum(1 for _, _, _, sim in oos_sims if sim < t)

        ans_rate = in_answered / len(golden_sims)
        ref_rate = oos_refused / len(oos_sims)
        combined_correct = in_answered + oos_refused
        combined_rate = combined_correct / (len(golden_sims) + len(oos_sims))

        print(
            f"| {t:.2f} | {in_answered} | {ans_rate:.4f} | {oos_refused} | {ref_rate:.4f} | {combined_correct} | {combined_rate:.4f} |"
        )

        # Tie-break: strictly greater (>) keeps the LOWER threshold when combined_rate ties
        if combined_rate > best_combined:
            best_combined = combined_rate
            best_thresh = t

    print(f"\nSelected Optimal Threshold (tie-break = lower): {best_thresh:.2f} (Combined Rate = {best_combined:.4f})")


if __name__ == "__main__":
    main()