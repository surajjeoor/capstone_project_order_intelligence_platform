from pathlib import Path

import numpy as np
import pandas as pd

from src.Audit import merge_and_verify_summaries, run_task7_eda
from src.data_cleaning import (
    _count_audit_missing,
    clean_orders,
    flag_outliers,
    print_df,
    split_orders,
)
from src.hypothesis_testing import (
    DEFAULT_REPORT_PATH as DEFAULT_HYPOTHESIS_REPORT_PATH,
    run_hypothesis_tests,
)

AUDIT_COLUMNS = ["distance_km", "prep_time_min", "rider_load", "weather"]
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_PATH = PROJECT_ROOT / "data" / "data_sources" / "orders.csv"
DEFAULT_AUDIT_PATH = PROJECT_ROOT / "reports" / "partA_data_audit.md"


if __name__ == "__main__":
    raw_data = pd.read_csv(DEFAULT_INPUT_PATH)
    cleaned_data = clean_orders(raw_data, audit_path=DEFAULT_AUDIT_PATH)

    audit_preview = pd.DataFrame(
        [
            {"Metric": "Cleaned shape", "Value": f"{cleaned_data.shape[0]} rows x {cleaned_data.shape[1]} cols"},
            {"Metric": "Audited missing cells remaining", "Value": _count_audit_missing(cleaned_data)},
            {"Metric": "order_ts range", "Value": f"{cleaned_data['order_ts'].min()} -> {cleaned_data['order_ts'].max()}"},
        ]
    )
    print_df(audit_preview, n=5, title="Cleaning Summary")
    print(f"Audit report saved to: {DEFAULT_AUDIT_PATH}")

    # Save cleaned dataset
    cleaned_path = DEFAULT_INPUT_PATH.parent / "cleaned_orders.csv"
    cleaned_data.to_csv(cleaned_path, index=False)
    print(f"Cleaned data saved to: {cleaned_path}")

    # Split cleaned dataset into 80% training and 20% testing
    train, test = split_orders(cleaned_data, seed=42)
    train_path = DEFAULT_INPUT_PATH.parent / "train.csv"
    test_path = DEFAULT_INPUT_PATH.parent / "test.csv"
    train.to_csv(train_path, index=False)
    test.to_csv(test_path, index=False)
    print(f"Training data saved to: {train_path}")
    print(f"Testing data saved to: {test_path}")

    # Flag outliers on train and test sets
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    tr_out, te_out, stats = flag_outliers(train_df, test_df)
    output_path = PROJECT_ROOT / "reports" / "outlier_report.md"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("# Outlier Report\n\n")
        f.write(f"Training Data Shape: {tr_out.shape}\n\n")
        f.write(f"Testing Data Shape: {te_out.shape}\n\n")
        f.write("## Outlier Statistics\n\n")
        f.write(pd.DataFrame([stats]).to_markdown(index=False))
        f.write("\n\n## Flagged Training Data Outliers\n\n")
        f.write(tr_out[tr_out["is_value_outlier"] == 1].to_markdown(index=False))
        f.write("\n\n## Flagged Testing Data Outliers\n\n")
        f.write(te_out[te_out["is_value_outlier"] == 1].to_markdown(index=False))
        f.write("\n")

    # Part A Task 5 & 6: Merge training set with restaurants.csv and customers.csv and verify with NumPy
    restaurants_df = pd.read_csv(DEFAULT_INPUT_PATH.parent / "restaurants.csv")
    customers_df = pd.read_csv(DEFAULT_INPUT_PATH.parent / "customers.csv")
    merged_dict = merge_and_verify_summaries(train_df, restaurants_df, customers_df)
    output_path_merged=PROJECT_ROOT/"reports"/"merged_report.md"
    f.write("# Merged Report\n\n")
    f.write("## Percentage of orders per city with delivery_time_min > 60\n\n")
    f.write(pd.DataFrame(merged_dict["pct_above_60_pd"]).to_markdown(index=False))
    f.write("\n")

    print(f"\n mean_eta_matrix_np: {merged_dict["mean_eta_matrix_np"]}")
    print(f"\n max_diff: {merged_dict["max_diff"]}\n")

    # Part A Task 7: Exploratory data analysis (strictly on training set + raw orders)
    result_dict = run_task7_eda(train_df, raw_data)

    output_path_2 = PROJECT_ROOT / "reports" / "EDA_report.md"
    output_path_2.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path_2, "w", encoding="utf-8") as f:
        f.write("# Exploratory Data Analysis Report\n\n")
        f.write("## Skewness Before and After `log1p` Transform\n\n")
        f.write(result_dict["skew_df"].to_markdown(index=False))
        f.write("\n\n## Top 3 Features Most Correlated with `delivery_time_min`\n\n")
        f.write(result_dict["top3_corr_df"].to_markdown(index=False))
        f.write("\n\n## Four-Dimension Data Quality Audit\n\n")
        f.write(result_dict["dq_df"].to_markdown(index=False))
        f.write("\n")
    print(f"EDA report saved to: {output_path_2}")

    # Part A Task 8: Hypothesis testing & 95% confidence interval on imputed training set
    hypothesis_results = run_hypothesis_tests(
        train_df, report_path=DEFAULT_HYPOTHESIS_REPORT_PATH
    )
    print_df(hypothesis_results["summary_df"], n=10, title="Hypothesis Testing Summary")
    print_df(hypothesis_results["ci_df"], n=5, title="95% CI of Mean delivery_time_min")
    print(f"Hypothesis testing report saved to: {DEFAULT_HYPOTHESIS_REPORT_PATH}")
