import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from app.assistant import VALID_LABELS, classify_ticket

CATEGORIES = [
    "delivery_delay",
    "refund",
    "wrong_item",
    "payment_failure",
    "food_quality",
    "account",
]

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TICKET_DATA=PROJECT_ROOT/'data'/'data_sources'/'tickets.csv'
ZERO_SHOT=PROJECT_ROOT/'prompts'/'triage_zero_shot.txt'
FEW_SHOT=PROJECT_ROOT/'prompts'/'triage_few_shot.txt'


def build_disjoint_few_shot_prompt(tickets_df: pd.DataFrame, eval_df: pd.DataFrame, template_path: str) -> str:
    eval_texts = set(eval_df["text"].tolist())
    pool_df = tickets_df[~tickets_df["text"].isin(eval_texts)].copy()

    examples = []
    selected_texts = []
    for cat in CATEGORIES:
        cat_candidates = pool_df[pool_df["category"] == cat]["text"].unique()
        assert len(cat_candidates) >= 1, f"No disjoint candidates available for category {cat}"
        # Deterministically pick the first unused text for this category
        chosen_text = sorted(cat_candidates)[0]
        selected_texts.append(chosen_text)
        examples.append(
            f'Ticket: "{chosen_text}"\nOutput: {json.dumps({"category": cat})}'
        )

    # Strict text-disjointness assertion required by rubric
    assert set(selected_texts).isdisjoint(eval_texts), "Data leakage: few-shot text found in eval set!"
    assert len(selected_texts) == 6, "Expected exactly 6 few-shot examples (one per category)."

    template = Path(template_path).read_text(encoding="utf-8")
    return template.replace("{few_shot_examples}", "\n\n".join(examples))


def evaluate_prompt(eval_df: pd.DataFrame, prompt_template: str, name: str):
    y_true = eval_df["category"].tolist()
    y_pred = []
    invalid_count = 0

    for text in eval_df["text"]:
        res = classify_ticket(text, prompt_template)
        if not res["is_valid"]:
            invalid_count += 1
            y_pred.append("__INVALID__")
        else:
            y_pred.append(res["category"])

    acc = accuracy_score(y_true, y_pred)
    invalid_rate = invalid_count / len(eval_df)

    # Per-class precision & recall over the 6 valid categories (invalid predictions count as false negatives)
    prec, rec, _, support = precision_recall_fscore_support(
        y_true, y_pred, labels=CATEGORIES, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=CATEGORIES)

    print(f"\n=== {name} ===")
    print(f"Accuracy: {acc:.4f} ({int(acc * len(eval_df))}/{len(eval_df)})")
    print(f"Invalid-Output Rate: {invalid_rate:.4f} ({invalid_count}/{len(eval_df)})")

    print("\nPer-Class Precision & Recall:")
    print("| Category | Support | Precision | Recall |")
    print("| :--- | :---: | :---: | :---: |")
    for cat, sup, p, r in zip(CATEGORIES, support, prec, rec):
        print(f"| `{cat}` | {sup} | {p:.4f} | {r:.4f} |")

    print("\n6x6 Confusion Matrix (Rows = True, Cols = Predicted):")
    header = "| True \\ Pred | " + " | ".join(f"`{c}`" for c in CATEGORIES) + " |"
    sep = "| :--- | " + " | ".join(":---:" for _ in CATEGORIES) + " |"
    print(header)
    print(sep)
    for i, cat in enumerate(CATEGORIES):
        row_vals = " | ".join(str(cm[i, j]) for j in range(len(CATEGORIES)))
        print(f"| `{cat}` | {row_vals} |")


def main():
    tickets = pd.read_csv(TICKET_DATA)
    eval_df = tickets.sample(100, random_state=42).reset_index(drop=True)

    zero_shot_prompt = Path(ZERO_SHOT).read_text(encoding="utf-8")
    few_shot_prompt = build_disjoint_few_shot_prompt(
        tickets, eval_df, FEW_SHOT
    )

    evaluate_prompt(eval_df, zero_shot_prompt, "Zero-Shot Triage")
    evaluate_prompt(eval_df, few_shot_prompt, "Few-Shot Triage (6 Disjoint Examples)")


if __name__ == "__main__":
    main()