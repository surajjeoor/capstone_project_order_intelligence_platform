import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_score, recall_score
from src.cancel_classifier_functions import DEFAULT_PARTB_REPORT_PATH

# Assumes from Task 15:
# - X_test, y_test (hold-out test set)
# - test_probs, test_preds (predicted probabilities and binary predictions at OPTIMAL_THRESHOLD)
# - OPTIMAL_THRESHOLD
from cancel_classifier_functions import x_test_base,y_test
from task_14.py import OPTIMAL_THRESHOLD

# 1. Build an analysis dataframe joining raw test features + predictions + outcome type
restaurants = pd.read_csv("data/restaurants.csv")
err_df = X_test.merge(
    restaurants[["restaurant_id", "cuisine", "rating", "avg_prep_min", "price_tier"]],
    on="restaurant_id",
    how="left",
)
err_df["y_true"] = y_test.values
err_df["y_prob"] = test_probs
err_df["y_pred"] = test_preds

ts = pd.to_datetime(err_df["order_ts"])
err_df["order_hour"] = ts.dt.hour
err_df["is_peak_hour"] = err_df["order_hour"].isin([12, 13, 14, 19, 20, 21]).astype(int)

conditions = [
    (err_df["y_true"] == 1) & (err_df["y_pred"] == 1),
    (err_df["y_true"] == 0) & (err_df["y_pred"] == 1),
    (err_df["y_true"] == 1) & (err_df["y_pred"] == 0),
    (err_df["y_true"] == 0) & (err_df["y_pred"] == 0),
]
err_df["outcome"] = np.select(conditions, ["TP", "FP", "FN", "TN"], default="Unknown")

# 2. Compare mean feature profiles across TP, FP, FN, TN
num_summary_cols = ["items", "order_value_inr", "distance_km", "rating", "avg_prep_min", "y_prob"]
print("=== Feature Means by Confusion Matrix Outcome ===")
print(err_df.groupby("outcome")[num_summary_cols].mean().round(3).to_string())

# 3. Inspect top-confidence False Positives & lowest-probability False Negatives
cols_to_show = [
    "order_id", "city", "weather", "payment_mode", "promo_used",
    "distance_km", "order_value_inr", "rating", "y_prob",
]

print("\n=== Top 5 High-Confidence False Positives (Flagged Risky, Actually Completed) ===")
print(
    err_df[err_df["outcome"] == "FP"]
    .sort_values("y_prob", ascending=False)[cols_to_show]
    .head(5)
    .to_string(index=False)
)

print("\n=== Top 5 Missed False Negatives (Predicted Safe, Actually Cancelled) ===")
print(
    err_df[err_df["outcome"] == "FN"]
    .sort_values("y_prob", ascending=True)[cols_to_show]
    .head(5)
    .to_string(index=False)
)

# 4. Subgroup Slicing across key operational dimensions
slice_cols = ["city", "weather", "payment_mode", "price_tier", "is_peak_hour"]

for col in slice_cols:
    print(f"\n=== Performance Slice by: {col} ===")
    slice_rows = []
    for val, grp in err_df.groupby(col, dropna=False):
        n_rows = len(grp)
        pos_rate = grp["y_true"].mean()
        pr_auc = average_precision_score(grp["y_true"], grp["y_prob"]) if grp["y_true"].sum() > 0 else np.nan
        rec = recall_score(grp["y_true"], grp["y_pred"], zero_division=0)
        prec = precision_score(grp["y_true"], grp["y_pred"], zero_division=0)
        slice_rows.append({
            col: val,
            "n": n_rows,
            "cancel_rate": round(pos_rate, 4),
            "PR-AUC": round(pr_auc, 4),
            "Recall": round(rec, 4),
            "Precision": round(prec, 4),
        })
    slice_cols_df=pd.DataFrame(slice_rows).sort_values("PR-AUC")
    print(slice_cols_df.to_string(index=False))

    output_path=DEFAULT_PARTB_REPORT_PATH

    with open(output_path,"w") as     f:
        f.write("##Task 16: Feature Means by Confusion Matrix Outcome \n")
        f.write(slice_cols_df.to_markdown(index=False))
