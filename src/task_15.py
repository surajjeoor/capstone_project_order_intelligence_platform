import json
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

# Assumes from Tasks 10–14:
# - final_calibrated_model (fitted on X_train, y_train in Task 13)
# - X_test, y_test (hold-out test set, untouched until now)
# - OPTIMAL_THRESHOLD (locked from Task 14 OOF analysis)
# - freq_counts (computed on train_df in Task 10)
from src.task_13 import best_pipe
from cancel_classifier_functions import x_test_base,y_test
from task_14.py import OPTIMAL_THRESHOLD
from cancel_classifier_functions import freq_counts
X_test=x_test_base

Path("reports/figures").mkdir(parents=True, exist_ok=True)
Path("models").mkdir(parents=True, exist_ok=True)

# 1. Single hold-out test evaluation
test_probs = final_calibrated_model.predict_proba(X_test)[:, 1]
test_preds = (test_probs >= OPTIMAL_THRESHOLD).astype(int)

test_pr_auc = average_precision_score(y_test, test_probs)
test_roc_auc = roc_auc_score(y_test, test_probs)
test_brier = brier_score_loss(y_test, test_probs)
test_prec = precision_score(y_test, test_preds, zero_division=0)
test_rec = recall_score(y_test, test_preds, zero_division=0)
test_f1 = f1_score(y_test, test_preds, zero_division=0)
tn, fp, fn, tp = confusion_matrix(y_test, test_preds).ravel()

print("=== Hold-Out Test Set Performance ===")
print(f"PR-AUC (Average Precision) : {test_pr_auc:.4f}")
print(f"ROC-AUC                    : {test_roc_auc:.4f}")
print(f"Brier Score                : {test_brier:.4f}")
print(f"Locked Threshold           : {OPTIMAL_THRESHOLD:.4f}")
print(f"Precision @ Threshold      : {test_prec:.4f}")
print(f"Recall @ Threshold         : {test_rec:.4f}")
print(f"F1 @ Threshold             : {test_f1:.4f}")
print(f"Confusion Matrix           : TP={tp}, FP={fp}, FN={fn}, TN={tn}")

# 2. Plot Precision-Recall Curve & Calibration (Reliability) Diagram side by side
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Left: Precision-Recall Curve
prec_curve, rec_curve, pr_thresholds = precision_recall_curve(y_test, test_probs)
no_skill = float(y_test.mean())

axes[0].plot(rec_curve, prec_curve, lw=2, label=f"Calibrated Model (PR-AUC = {test_pr_auc:.3f})")
axes[0].axhline(no_skill, linestyle="--", color="gray", label=f"No-Skill Baseline ({no_skill:.3f})")
axes[0].scatter([test_rec], [test_prec], color="red", zorder=5, s=60, label=f"Chosen Threshold ({OPTIMAL_THRESHOLD:.2f})")
axes[0].set_xlabel("Recall (Cancellations Caught)")
axes[0].set_ylabel("Precision")
axes[0].set_title("Test Set Precision-Recall Curve")
axes[0].legend(loc="upper right")
axes[0].grid(alpha=0.3)

# Right: Calibration / Reliability Diagram
prob_true, prob_pred = calibration_curve(y_test, test_probs, n_bins=10, strategy="quantile")

axes[1].plot(prob_pred, prob_true, marker="o", lw=2, label=f"Calibrated Model (Brier = {test_brier:.4f})")
axes[1].plot([0, prob_pred.max()], [0, prob_pred.max()], linestyle="--", color="gray", label="Perfect Calibration")
axes[1].set_xlabel("Mean Predicted Probability")
axes[1].set_ylabel("Observed Cancellation Rate")
axes[1].set_title("Test Set Reliability Diagram (Quantile Bins)")
axes[1].legend(loc="upper left")
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("reports/figures/stage2_pr_and_calibration.png", dpi=150)
plt.close()
print("Saved figure to reports/figures/stage2_pr_and_calibration.png")

# 3. Serialize the end-to-end pipeline and threshold metadata
joblib.dump(final_calibrated_model, "models/cancel_pipeline.joblib")

with open("models/cancel_meta.json", "w") as f:
    json.dump(
        {
            "optimal_threshold": float(OPTIMAL_THRESHOLD),
            "test_pr_auc": float(test_pr_auc),
            "test_roc_auc": float(test_roc_auc),
            "test_brier_score": float(test_brier),
        },
        f,
        indent=2,
    )

# 4. Immediate round-trip verification (guarantees Part E compatibility)
reloaded_model = joblib.load("models/cancel_pipeline.joblib")
reloaded_probs = reloaded_model.predict_proba(X_test.iloc[:5])[:, 1]
max_diff = float(np.max(np.abs(test_probs[:5] - reloaded_probs)))
print(f"Serialized pipeline verified (max diff = {max_diff:.2e})")