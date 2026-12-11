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

#Task 14: Threshold Optimization & Cost Analysis
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (confusion_matrix, f1_score, precision_recall_curve, 
                           precision_score, recall_score)
from src.cancel_classifier_functions import train_y
from src.task_13 import oof_best_probs  # Assuming this is your best calibrated OOF predictions

# -----------------------------------------------------------------------------
# 1. SETUP & BUSINESS COSTS
# -----------------------------------------------------------------------------
# Define costs based on your problem description (Adjust these if your rubric specifies exact values)
COST_FN = 250.0  # False Negative: Wasted preparation + rider penalty
COST_FP = 25.0   # False Positive: Proactive customer check-in / minor delay penalty

# Create a range of thresholds to evaluate
thresholds = np.linspace(0.02, 0.50, 97) # Covers 2% to 50% in 0.5% increments

rows = []

for t in thresholds:
    # Apply threshold to OOF probabilities to get binary predictions
    preds = (oof_best_probs >= t).astype(int)
    
    # Calculate confusion matrix components
    tn, fp, fn, tp = confusion_matrix(train_y, preds).ravel()
    
    # Calculate metrics
    prec = precision_score(train_y, preds, zero_division=0)
    rec = recall_score(train_y, preds, zero_division=0)
    f1 = f1_score(train_y, preds, zero_division=0)
    
    # Calculate business costs
    total_cost = (fn * COST_FN) + (fp * COST_FP)
    avg_cost_per_order = total_cost / len(train_y)
    
    # Calculate flag rate (Operational Load)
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

# -----------------------------------------------------------------------------
# 2. SELECT BEST STRATEGY
# -----------------------------------------------------------------------------

# Strategy A: Best F1 Score (Standard ML Optimization)
best_f1_row = thresh_df.loc[thresh_df["f1"].idxmax()]

# Strategy B: Minimum Business Cost (Recommended Strategy)
best_cost_row = thresh_df.loc[thresh_df["total_cost_inr"].idxmin()]

# Strategy C: High Recall (Operational Target: Catch >= 60% of cancellations)
recall_target_threshold = 0.60
recall_candidates = thresh_df[thresh_df["recall"] >= recall_target_threshold]
best_recall_target_row = (
    recall_candidates.loc[recall_candidates["precision"].idxmax()] 
    if not recall_candidates.empty 
    else best_cost_row # Fallback if 60% recall is impossible
)

# Summary Table
summary = pd.DataFrame([
    {"Strategy": "Default (0.50)", **thresh_df.loc[(thresh_df["threshold"] - 0.50).abs().idxmin()].to_dict()},
    {"Strategy": "Max F1 Score", **best_f1_row.to_dict()},
    {"Strategy": "Min Expected Cost", **best_cost_row.to_dict()},
    {"Strategy": f"High Recall (>= {recall_target_threshold*100}%)", **best_recall_target_row.to_dict()}
])[
    ["Strategy", "threshold", "precision", "recall", "f1", "flag_rate", "cost_per_order_inr"]
]

# -----------------------------------------------------------------------------
# 3. SAVE RESULTS
# -----------------------------------------------------------------------------
from src.cancel_classifier_functions import DEFAULT_PARTB_REPORT_PATH
# output_path = "../output/partb/task_14/threshold_analysis.txt"
output_path = DEFAULT_PARTB_REPORT_PATH
import os
os.makedirs(os.path.dirname(output_path), exist_ok=True)

with open(output_path, "w", encoding="utf-8") as f:
    f.write("Task 14: Threshold Optimization & Cost Analysis\n")
    f.write("="*60 + "\n\n")
    
    f.write("1. Candidate Thresholds (Out-of-Fold)\n")
    f.write("="*60 + "\n")
    f.write(summary.to_markdown(index=False))
    f.write("\n\n")

    f.write("2. Business Logic: Why 'Min Expected Cost' Wins\n")
    f.write("-"*60 + "\n")
    f.write("While Max F1 is mathematically optimal for the F1 metric, it often fails in rare-event business problems because:\n")
    f.write(" - It ignores the relative costs of errors. Here, missing a cancellation (FN) costs 10x more than a false alarm (FP).\n")
    f.write(f" - A strategy ignoring costs might flag 10% of orders (high flag_rate), leading to "
            f"high operational overhead.\n")
    f.write(f"The 'Min Expected Cost' strategy directly optimizes the business objective: "
            f"Total INR Cost = (FN * {COST_FN}) + (FP * {COST_FP}).\n\n")

    f.write("3. Chosen Threshold for Task 15\n")
    f.write("-"*60 + "\n")
    OPTIMAL_THRESHOLD = float(best_cost_row["threshold"])
    f.write(f"Optimal Threshold (Min Cost): {OPTIMAL_THRESHOLD:.4f}\n")
    f.write(f"Precision: {best_cost_row['precision']:.3f}\n")
    f.write(f"Recall: {best_cost_row['recall']:.3f}\n")
    f.write(f"Flag Rate: {best_cost_row['flag_rate']:.3f} ({best_cost_row['flag_rate']*100:.1f}% of orders)\n")
    f.write(f"Expected Cost per Order: INR {best_cost_row['cost_per_order_inr']:.2f}\n")
    f.write(summary.to_markdown(index=False))

print(f"\n✅ Threshold analysis complete. Results saved to {output_path}")
print(summary.to_string(index=False))
