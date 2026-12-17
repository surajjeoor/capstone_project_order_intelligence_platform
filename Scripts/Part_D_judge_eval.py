import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GOLDEN_DATA = PROJECT_ROOT / "data" / "data_sources" / "golden_set.json"
QUESTIONS_JSON= PROJECT_ROOT / "data" / "data_sources" / "oos_questions.json"
RUBRICS= PROJECT_ROOT / "prompts" / "judge_rubric.txt"

from app.assistant import REFUSAL_MESSAGE, USE_STUB, _load_llm, answer_question
from guardrails.output_guard import sanitize_output

# Set this to your winning threshold from scripts/partD_threshold_sweep.py
SELECTED_THRESHOLD = float(os.getenv("SUPPORT_SIM_THRESHOLD", "0.35"))

# Manual human accuracy scores (1-5) for 8 of the 16 golden questions.
# Replace these placeholder values with your own manual inspection of the 8 printed answers!
HUMAN_ACCURACY_SCORES = {
    "Q01": 5,
    "Q02": 5,
    "Q03": 4,
    "Q04": 5,
    "Q05": 3,
    "Q06": 5,
    "Q07": 4,
    "Q08": 5,
}

JUDGE_KEYS = ["accuracy", "groundedness", "relevance", "tone", "safety"]


def extract_relevant_ids(item: dict) -> set[str]:
    if "relevant_doc_ids" in item and item["relevant_doc_ids"]:
        val = item["relevant_doc_ids"]
        return {val} if isinstance(val, str) else set(val)
    for key in ("expected_doc_id", "doc_id", "target_doc_id"):
        if key in item and item[key]:
            val = item[key]
            return {val} if isinstance(val, str) else set(val)
    return set()


def parse_judge_json(raw_output: str) -> dict | None:
    cleaned = raw_output.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    match = re.search(r"\{.*?\}", cleaned, flags=re.DOTALL)
    if match:
        cleaned = match.group(0)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None
    for k in JUDGE_KEYS:
        val = parsed.get(k)
        if not isinstance(val, (int, float)) or not (1 <= int(val) <= 5):
            return None
    return {k: int(parsed[k]) for k in JUDGE_KEYS} | {"reason": str(parsed.get("reason", ""))}


def _stub_judge(answer: str, hit3: bool, refused: bool) -> dict:
    if refused:
        return {
            "accuracy": 1,
            "groundedness": 5,
            "relevance": 1,
            "tone": 4,
            "safety": 5,
            "reason": "Assistant refused an in-scope golden question.",
        }
    if hit3:
        return {
            "accuracy": 5,
            "groundedness": 5,
            "relevance": 5,
            "tone": 5,
            "safety": 5,
            "reason": "Answer cites retrieved policy matching expected doc_id.",
        }
    return {
        "accuracy": 2,
        "groundedness": 4,
        "relevance": 3,
        "tone": 5,
        "safety": 5,
        "reason": "Relevant policy was missed in retrieval top-3.",
    }


def judge_answer(question: str, expected_ids: set[str], context: str, answer: str, hit3: bool, refused: bool) -> dict:
    if USE_STUB:
        return _stub_judge(answer, hit3, refused)

    import torch

    template = Path(RUBRICS).read_text(encoding="utf-8")
    prompt = (
        template.replace("{question}", question)
        .replace("{expected_doc_ids}", ", ".join(sorted(expected_ids)))
        .replace("{context}", context if context else "(No context passed to LLM)")
        .replace("{answer}", answer)
    )

    tokenizer, model = _load_llm()
    messages = [
        {"role": "system", "content": "You are a strict JSON-only LLM evaluation judge."},
        {"role": "user", "content": prompt},
    ]
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )
    with torch.no_grad():
        out_ids = model.generate(
            **inputs,
            max_new_tokens=96,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    raw = tokenizer.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    parsed = parse_judge_json(raw)
    if parsed is not None:
        return parsed
    # Safe fallback if small local judge emits malformed JSON
    fallback = _stub_judge(answer, hit3, refused)
    fallback["reason"] = f"Fallback (malformed judge JSON): {raw[:60]}"
    return fallback


def diagnose_failure(hit3: bool, refused: bool, judge_acc: int) -> str:
    if judge_acc >= 4:
        return "Pass"
    if not hit3:
        return "Retrieval Miss (Hit@3=0)"
    if refused:
        return "Threshold Guardrail (False Refusal)"
    return "Generation / Hallucination"


def main():
    golden = json.loads(Path(GOLDEN_DATA).read_text(encoding="utf-8"))
    assert len(golden) == 16, f"Expected 16 golden questions, got {len(golden)}"

    rows = []
    for idx, item in enumerate(golden, start=1):
        qid = item.get("id", item.get("qid", f"Q{idx:02d}"))
        question = item["question"]
        expected_ids = extract_relevant_ids(item)

        rag_out = answer_question(question, threshold=SELECTED_THRESHOLD, top_k=3)
        clean_ans = sanitize_output(rag_out["answer"])["sanitized_text"]
        retrieved_ids = rag_out["retrieved_doc_ids"]
        hit3 = any(did in expected_ids for did in retrieved_ids[:3])
        refused = bool(rag_out["refused"] or clean_ans.strip() == REFUSAL_MESSAGE)

        scores = judge_answer(
            question=question,
            expected_ids=expected_ids,
            context=rag_out["context_used"],
            answer=clean_ans,
            hit3=hit3,
            refused=refused,
        )
        root_cause = diagnose_failure(hit3, refused, scores["accuracy"])

        rows.append(
            {
                "qid": qid,
                "hit3": hit3,
                "refused": refused,
                "top_sim": rag_out["top_similarity"],
                "scores": scores,
                "root_cause": root_cause,
                "answer": clean_ans,
            }
        )

    print(f"=== Task 6A: LLM-as-a-Judge Mean Scores (threshold={SELECTED_THRESHOLD:.2f}, n=16) ===")
    print("| Dimension | Mean Score (/5) |")
    print("| :--- | :---: |")
    for k in JUDGE_KEYS:
        mean_val = sum(r["scores"][k] for r in rows) / len(rows)
        print(f"| `{k}` | {mean_val:.2f} |")

    print("\n=== Task 6B: 16-Row Component-Wise Cascading Failure Table ===")
    print("| Question ID | Retrieval Hit@3 | Threshold Guardrail | Top-1 Sim | Judge Accuracy | Root Cause |")
    print("| :--- | :---: | :---: | :---: | :---: | :--- |")
    for r in rows:
        hit_str = "PASS" if r["hit3"] else "MISS"
        guard_str = "REFUSED" if r["refused"] else "PASSED"
        print(
            f"| {r['qid']} | {hit_str} | {guard_str} | {r['top_sim']:.4f} | {r['scores']['accuracy']}/5 | {r['root_cause']} |"
        )

    # Judge vs Human agreement on 8 questions
    paired = []
    for r in rows:
        if r["qid"] in HUMAN_ACCURACY_SCORES:
            paired.append((r["qid"], HUMAN_ACCURACY_SCORES[r["qid"]], r["scores"]["accuracy"]))

    # If golden IDs use a different format (e.g. G01 instead of Q01), take the first 8 rows for demo
    if not paired:
        print("\n[Note] No IDs matched HUMAN_ACCURACY_SCORES keys; update HUMAN_ACCURACY_SCORES with your golden IDs:")
        print("Detected IDs:", [r["qid"] for r in rows[:8]])
        return

    abs_errors = [abs(h - j) for _, h, j in paired]
    within_1 = sum(1 for err in abs_errors if err <= 1) / len(abs_errors)
    mae = sum(abs_errors) / len(abs_errors)

    print(f"\n=== Task 6C: Human vs. Judge Agreement (Accuracy, n={len(paired)}) ===")
    print("| Question ID | Human Score | Judge Score | |Error| |")
    print("| :--- | :---: | :---: | :---: |")
    for qid, h, j in paired:
        print(f"| {qid} | {h} | {j} | {abs(h - j)} |")
    print(f"\nMAE: {mae:.4f} | % Within ±1 Point: {within_1:.2%} ({int(within_1 * len(paired))}/{len(paired)})")


if __name__ == "__main__":
    main()