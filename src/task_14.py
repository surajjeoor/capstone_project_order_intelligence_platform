import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.cancel_prediction import DEFAULT_PARTB_REPORT_PATH, train_y as y_train
from src.task_13 import oof_best_probs

# Business cost weights (INR)
COST_FN = 250.0  # Missed cancellation: wasted prep + rider dispatch
COST_FP = 25.0   # False alarm: proactive customer check-in / minor delay

# Sweep thresholds from 0.05 to 0.95 in 0.005 increments on OOF training predictions
thresholds = np.round(np.linspace(0.05, 0.95, 181), 4)
rows = []

for t in thresholds:
    preds = (oof_best_probs >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_train, preds).ravel()

    prec = precision_score(y_train, preds, zero_division=0)
    rec = recall_score(y_train, preds, zero_division=0)
    f1 = f1_score(y_train, preds, zero_division=0)
    total_cost = (fn * COST_FN) + (fp * COST_FP)
    avg_cost_per_order = total_cost / len(y_train)
    cost_per_1000 = avg_cost_per_order * 1000.0
    flag_rate = float(preds.mean())

    rows.append(
        {
            "threshold": float(t),
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1": round(float(f1), 4),
            "flag_rate": round(flag_rate, 4),
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "total_cost_inr": round(float(total_cost), 2),
            "cost_per_order_inr": round(float(avg_cost_per_order), 2),
            "cost_per_1000_orders_inr": round(float(cost_per_1000), 2),
        }
    )

thresh_df = pd.DataFrame(rows)

# Strategy A: Best F1 score
best_f1_row = thresh_df.loc[thresh_df["f1"].idxmax()]

# Strategy B: Minimum expected business cost
best_cost_row = thresh_df.loc[thresh_df["total_cost_inr"].idxmin()]

# Strategy C: High recall target (>= 60%)
recall_target_threshold = 0.60
recall_candidates = thresh_df[thresh_df["recall"] >= recall_target_threshold]
best_recall_target_row = (
    recall_candidates.loc[recall_candidates["precision"].idxmax()]
    if not recall_candidates.empty
    else best_cost_row
)

default_row = thresh_df.loc[(thresh_df["threshold"] - 0.50).abs().idxmin()]

summary = pd.DataFrame(
    [
        {"Strategy": "Default (0.50)", **default_row.to_dict()},
        {"Strategy": "Max F1 Score", **best_f1_row.to_dict()},
        {"Strategy": "Min Expected Cost", **best_cost_row.to_dict()},
        {
            "Strategy": f"High Recall (>= {recall_target_threshold * 100:.0f}%)",
            **best_recall_target_row.to_dict(),
        },
    ]
)[
    [
        "Strategy",
        "threshold",
        "precision",
        "recall",
        "f1",
        "flag_rate",
        "cost_per_order_inr",
        "cost_per_1000_orders_inr",
    ]
]

OPTIMAL_THRESHOLD = float(best_cost_row["threshold"])

if __name__ == "__main__":
    DEFAULT_PARTB_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(DEFAULT_PARTB_REPORT_PATH, "a", encoding="utf-8") as f:
        f.write("\n## Task 14 — Threshold Optimization & Cost Analysis (OOF)\n\n")
        f.write(
            f"Cost weights: `FN = INR {COST_FN:.0f}`, `FP = INR {COST_FP:.0f}` "
            "(swept `0.05` to `0.95` on training out-of-fold probabilities only).\n\n"
        )
        f.write(summary.to_markdown(index=False))
        f.write("\n\n**Chosen Threshold for Task 15:**\n")
        f.write(f"- **Optimal Threshold (Min Cost):** `{OPTIMAL_THRESHOLD:.4f}`\n")
        f.write(f"- **Precision:** `{best_cost_row['precision']:.4f}`\n")
        f.write(f"- **Recall:** `{best_cost_row['recall']:.4f}`\n")
        f.write(
            f"- **Flag Rate:** `{best_cost_row['flag_rate']:.4f}` "
            f"({best_cost_row['flag_rate'] * 100:.1f}% of orders)\n"
        )
        f.write(
            f"- **Expected OOF Cost:** `INR {best_cost_row['cost_per_order_inr']:.2f}` per order "
            f"(`INR {best_cost_row['cost_per_1000_orders_inr']:.2f}` per 1,000 orders)\n\n"
        )

    print(f"Threshold analysis complete. Appended results to {DEFAULT_PARTB_REPORT_PATH}")
    print(summary.to_string(index=False))
    print(f"\nLocked Optimal Threshold for Task 15: {OPTIMAL_THRESHOLD:.4f}")
