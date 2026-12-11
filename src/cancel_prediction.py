import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["LOKY_MAX_CPU_COUNT"] = "4"

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.features import (
    DEFAULT_RESTAURANTS_PATH,
    DEFAULT_TEST_PATH,
    DEFAULT_TRAIN_PATH,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PARTB_REPORT_PATH = PROJECT_ROOT / "reports" / "partB_cancel_risk.md"

# Load raw datasets once at module level
train_df = pd.read_csv(DEFAULT_TRAIN_PATH)
test_df = pd.read_csv(DEFAULT_TEST_PATH)
restaurants_df = pd.read_csv(DEFAULT_RESTAURANTS_PATH)

train_y = train_df["cancelled"]
train_x_raw = train_df.drop(columns=["cancelled"])

test_y = test_df["cancelled"]
test_x_raw = test_df.drop(columns=["cancelled"])

# Frequency map computed strictly from training data
freq_counts = train_df["restaurant_id"].value_counts().to_dict()

STAGE2_NUM_COLS = [
    "items",
    "order_value_inr",
    "distance_km",
    "rating",
    "avg_prep_min",
    "restaurant_freq",
    "order_hour",
    "hour_sin",
    "hour_cos",
    "is_peak_hour",
    "is_weekend",
    "value_per_item",
]

STAGE2_CAT_COLS = [
    "city",
    "weather",
    "payment_mode",
    "promo_used",
    "cuisine",
    "price_tier",
]

FORBIDDEN_LEAKY_COLS = {
    "cancelled",
    "refund_issued",
    "delivery_time_min",
    "prep_time_min",
    "rider_load",
    "order_id",
    "customer_id",
    "restaurant_id",
    "order_ts",
}

STAGE2_FEATURE_COLS = STAGE2_NUM_COLS + STAGE2_CAT_COLS


def build_features_without_leaky(df: pd.DataFrame, freq_counts: dict) -> pd.DataFrame:
    out = df.copy()

    # 1. Join static restaurant metadata (using preloaded restaurants_df)
    out = out.merge(
        restaurants_df[["restaurant_id", "cuisine", "rating", "avg_prep_min", "price_tier"]],
        on="restaurant_id",
        how="left",
    )

    # 2. Frequency-encode restaurant_id (unseen restaurants default to 0)
    out["restaurant_freq"] = out["restaurant_id"].map(freq_counts).fillna(0)

    # 3. Parse order_ts into cyclical & peak-hour features
    ts = pd.to_datetime(out["order_ts"])
    out["order_hour"] = ts.dt.hour
    out["hour_sin"] = np.sin(2 * np.pi * out["order_hour"] / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * out["order_hour"] / 24.0)
    out["is_peak_hour"] = out["order_hour"].isin([12, 13, 14, 19, 20, 21]).astype(int)
    out["is_weekend"] = (ts.dt.day_of_week >= 5).astype(int)

    # 4. Domain ratio feature
    out["value_per_item"] = out["order_value_inr"] / out["items"].clip(lower=1)

    # 5. Return strictly the leak-free feature matrix in fixed column order
    return out[STAGE2_FEATURE_COLS]


def make_leaky_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.merge(restaurants_df, on="restaurant_id", how="left")
    ts = pd.to_datetime(out["order_ts"])
    out["order_hour"] = ts.dt.hour
    out["day_of_week"] = ts.dt.day_of_week
    drop_cols = ["order_id", "customer_id", "restaurant_id", "order_ts", "cancelled"]
    return out.drop(columns=[c for c in drop_cols if c in out.columns])


if __name__ == "__main__":
    DEFAULT_PARTB_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # --- Task 9: Dummy Baselines & Class Counts ---
    dumb_model = DummyClassifier(strategy="most_frequent").fit(train_x_raw, train_y)
    dumb_model_pred = dumb_model.predict(test_x_raw)

    no_skill_model = DummyClassifier(strategy="prior").fit(train_x_raw, train_y)
    no_skill_probs = no_skill_model.predict_proba(test_x_raw)[:, 1]

    dummy_acc = accuracy_score(test_y, dumb_model_pred)
    noskill_pr = average_precision_score(test_y, no_skill_probs)

    print(f"Dummy 'never cancelled' Accuracy: {dummy_acc:.4f} ({dummy_acc*100:.2f}%)")
    print(f"No-skill Precision-Recall AUC:  {noskill_pr:.4f}")
    print("Train class counts:\n", train_y.value_counts())
    print("Test class counts:\n", test_y.value_counts())

    with open(DEFAULT_PARTB_REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("# Part B — Stage 2: Order Cancellation Risk Report\n\n")
        f.write("## Task 9 — Framing & Imbalance Diagnostics\n\n")
        f.write(f"- **Train counts:** `0` = {(train_y == 0).sum()} ({(train_y == 0).mean()*100:.2f}%), `1` = {(train_y == 1).sum()} ({train_y.mean()*100:.2f}%)\n")
        f.write(f"- **Test counts:** `0` = {(test_y == 0).sum()} ({(test_y == 0).mean()*100:.2f}%), `1` = {(test_y == 1).sum()} ({test_y.mean()*100:.2f}%)\n")
        f.write(f"- **Dummy 'never cancelled' Accuracy:** {dummy_acc:.4f} ({dummy_acc*100:.2f}%)\n")
        f.write(f"- **No-skill Precision-Recall AUC:** {noskill_pr:.4f}\n\n")
        f.write("**Why Accuracy & ROC-AUC mislead:** A dummy model predicting all orders as non-cancelled achieves 93.38% accuracy while catching 0 cancellations, and ROC-AUC gets inflated by the huge number of easy true negatives.\n\n")
        f.write("**Why PR-AUC is preferred:** Precision-Recall AUC focuses directly on the rare positive class (`cancelled = 1`), measuring the trade-off between catching true cancellations (recall) and avoiding false alarms (precision) without dilution from majority negatives.\n\n")

    # --- Task 10: Leakage Experiment & Leak-Free Verification ---
    X_train_leaky = make_leaky_features(train_df)
    X_test_leaky = make_leaky_features(test_df)

    num_cols = X_train_leaky.select_dtypes(include=["number", "bool"]).columns.tolist()
    cat_cols = X_train_leaky.select_dtypes(include=["object", "string", "category"]).columns.tolist()

    leaky_pipe = Pipeline([
        ("prep", ColumnTransformer([
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(drop="first", handle_unknown="ignore"))]), cat_cols),
        ])),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    leaky_pipe.fit(X_train_leaky, train_y)
    y_prob_leaky = leaky_pipe.predict_proba(X_test_leaky)[:, 1]
    leaky_roc = roc_auc_score(test_y, y_prob_leaky)
    leaky_pr = average_precision_score(test_y, y_prob_leaky)

    print(f"Leaky Model Test ROC-AUC: {leaky_roc:.4f}")
    print(f"Leaky Model Test PR-AUC:  {leaky_pr:.4f}")

    # Sanity check on leak-free features
    x_test_preview = build_features_without_leaky(test_x_raw, freq_counts)
    leaky_check = [c for c in x_test_preview.columns if c in FORBIDDEN_LEAKY_COLS]
    assert len(leaky_check) == 0, f"Leaky columns found: {leaky_check}"

    with open(DEFAULT_PARTB_REPORT_PATH, "a", encoding="utf-8") as f:
        f.write("## Task 10 — Leakage Check & Leak-Free Feature Setup\n\n")
        f.write(f"- **Leaky Model Test ROC-AUC:** {leaky_roc:.4f}\n")
        f.write(f"- **Leaky Model Test PR-AUC:** {leaky_pr:.4f}\n\n")
        f.write("- **Why `refund_issued` leaks:** Refunds are only issued after an order is cancelled or fails delivery—it is an effect of cancellation, not an input available at checkout.\n")
        f.write("- **Why `delivery_time_min` leaks:** Cancelled orders never complete delivery, so `delivery_time_min` is systematically `NaN` whenever `cancelled == 1`.\n\n")

    # --- Task 11: Logistic Regression Baseline ---
    preprocess_linear = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), STAGE2_NUM_COLS),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(drop="first", handle_unknown="ignore"))]), STAGE2_CAT_COLS),
    ])

    logreg_pipeline = Pipeline([
        ("features", FunctionTransformer(build_features_without_leaky, kw_args={"freq_counts": freq_counts})),
        ("preprocess", preprocess_linear),
        ("model", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
    ])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {"pr_auc": "average_precision", "roc_auc": "roc_auc", "f1_default": "f1"}

    cv_results = cross_validate(logreg_pipeline, train_x_raw, train_y, cv=cv, scoring=scoring, n_jobs=1)

    lr_pr = f"{cv_results['test_pr_auc'].mean():.4f} ± {cv_results['test_pr_auc'].std():.4f}"
    lr_roc = f"{cv_results['test_roc_auc'].mean():.4f} ± {cv_results['test_roc_auc'].std():.4f}"
    lr_f1 = f"{cv_results['test_f1_default'].mean():.4f} ± {cv_results['test_f1_default'].std():.4f}"

    print(f"PR-AUC (Average Precision)  : {lr_pr}")
    print(f"ROC-AUC                     : {lr_roc}")
    print(f"F1 (at 0.5 threshold)       : {lr_f1}")

    with open(DEFAULT_PARTB_REPORT_PATH, "a", encoding="utf-8") as f:
        f.write("## Task 11 — Logistic Regression Baseline (5-Fold Stratified CV)\n\n")
        f.write(f"- **PR-AUC:** {lr_pr}\n")
        f.write(f"- **ROC-AUC:** {lr_roc}\n")
        f.write(f"- **F1 (at 0.5 threshold):** {lr_f1}\n\n")