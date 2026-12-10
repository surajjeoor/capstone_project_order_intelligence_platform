import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)

# Assumes y_train and oof_best_probs (from your chosen calibrated model in Task 13)
# are already computed on the training set.
from src.cancel_classifier_functions import train_y
from src.task_13 import oof_best_probs
# Define realistic business costs (adjust if your rubric specifies exact rupee weights)
COST_FN = 250.0  # Missed cancellation: wasted prep + rider dispatch
COST_FP = 25.0   # False alarm: proactive customer check-in / minor delay

thresholds = np.linspace(0.02, 0.50, 97)
rows = []

for t in thresholds:
    preds = (oof_best_probs >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_train, preds).ravel()

    prec = precision_score(y_train, preds, zero_division=0)
    rec = recall_score(y_train, preds, zero_division=0)
    f1 = f1_score(y_train, preds, zero_division=0)
    total_cost = (fn * COST_FN) + (fp * COST_FP)
    avg_cost_per_order = total_cost / len(y_train)
    flag_rate = preds.mean()

    rows.append({
        "threshold": round(float(t), 4),
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "flag_rate": flag_rate,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "total_cost_inr": total_cost,
        "cost_per_order_inr": avg_cost_per_order,
    })

thresh_df = pd.DataFrame(rows)

# 1. Best F1 threshold
best_f1_row = thresh_df.loc[thresh_df["f1"].idxmax()]

# 2. Minimum business cost threshold
best_cost_row = thresh_df.loc[thresh_df["total_cost_inr"].idxmin()]

# 3. High-recall operational target (e.g., catching >= 60% of cancellations)
recall_candidates = thresh_df[thresh_df["recall"] >= 0.60]
best_recall_target_row = (
    recall_candidates.loc[recall_candidates["precision"].idxmax()]
    if not recall_candidates.empty
    else best_cost_row
)

print("--- Candidate Thresholds (Out-of-Fold) ---")
summary = pd.DataFrame([
    {"Strategy": "Default (0.50)", **thresh_df.loc[(thresh_df["threshold"] - 0.50).abs().idxmin()].to_dict()},
    {"Strategy": "Max F1", **best_f1_row.to_dict()},
    {"Strategy": "Min Expected Cost", **best_cost_row.to_dict()},
    {"Strategy": "Recall >= 60% Target", **best_recall_target_row.to_dict()},
])[["Strategy", "threshold", "precision", "recall", "f1", "flag_rate", "cost_per_order_inr"]]

print(summary.to_string(index=False))

# Lock in your chosen threshold for Task 15 test evaluation
OPTIMAL_THRESHOLD = float(best_cost_row["threshold"])
print(f"\nLocked Optimal Threshold for Task 15: {OPTIMAL_THRESHOLD:.4f}")