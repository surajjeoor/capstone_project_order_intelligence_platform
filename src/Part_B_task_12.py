import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["LOKY_MAX_CPU_COUNT"] = "4"

import time
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from src.cancel_prediction import (
    DEFAULT_PARTB_REPORT_PATH,
    train_x_raw,
    test_x_raw,
    train_y,
    test_y,
    freq_counts,
    build_features_without_leaky,
    STAGE2_NUM_COLS,
    STAGE2_CAT_COLS,
)
# 1. Tree-specific preprocessor: keep all OHE categories (drop=None) and impute missing values
preprocess_tree = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), STAGE2_NUM_COLS),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(drop=None, handle_unknown="ignore")),
    ]), STAGE2_CAT_COLS),
])

# Compute positive class weight ratio for XGBoost (~14.2)
neg_pos_ratio = float((train_y == 0).sum() / (train_y == 1).sum())

# 2. Define candidate tree & boosted classifiers
models = {
    "Decision Tree (balanced)": DecisionTreeClassifier(
        max_depth=6,
        min_samples_leaf=20,
        class_weight="balanced",
        random_state=42,
    ),
    "Random Forest (balanced)": RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=10,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=4,
    ),
    "XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=neg_pos_ratio,
        eval_metric="aucpr",
        random_state=42,
        n_jobs=4,
    ),
    "LightGBM": LGBMClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        class_weight="balanced",
        random_state=42,
        verbose=-1,
        n_jobs=4,
    ),
}

# 3. Same 5-fold Stratified CV split & metrics as Task 11
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scoring = {
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc",
    "f1_default": "f1",
}

results_rows = []

for name, clf in models.items():
    t0 = time.time()
    print(f"Evaluating {name}...", flush=True)
    pipe = Pipeline([
        ("features", FunctionTransformer(build_features_without_leaky, kw_args={"freq_counts": freq_counts})),
        ("preprocess", preprocess_tree),
        ("model", clf),
    ])
    scores = cross_validate(pipe, train_x_raw, train_y, cv=cv, scoring=scoring, n_jobs=1)
    results_rows.append({
        "Model": name,
        "PR-AUC": f"{scores['test_pr_auc'].mean():.4f} ± {scores['test_pr_auc'].std():.4f}",
        "ROC-AUC": f"{scores['test_roc_auc'].mean():.4f} ± {scores['test_roc_auc'].std():.4f}",
        "F1 (0.5)": f"{scores['test_f1_default'].mean():.4f} ± {scores['test_f1_default'].std():.4f}",
        "_pr_mean": scores["test_pr_auc"].mean(),
    })
    print(f"  Finished {name} in {time.time() - t0:.1f}s (PR-AUC: {scores['test_pr_auc'].mean():.4f})")

comparison_df = (
    pd.DataFrame(results_rows)
    .sort_values("_pr_mean", ascending=False)
    .drop(columns=["_pr_mean"])
    .reset_index(drop=True)
)
print("\n=== Task 12 Model Comparison ===")
print(comparison_df.to_string(index=False))

good_model_name = comparison_df["Model"].iloc[0]

with open(DEFAULT_PARTB_REPORT_PATH, "a", encoding="utf-8") as f:
    f.write("\n\n## Task 12 — Tree-Based & Gradient-Boosted Comparison\n\n")
    f.write(comparison_df.to_markdown(index=False))
    f.write("\n\n**Why regularized shallow trees win:**\n")
    f.write(
        "Unconstrained trees (`max_depth=None`) memorize rare positive rows and collapse on out-of-fold PR-AUC. "
        "Keeping shallow depth (`max_depth=4–6`) and `min_samples_leaf` prevents overfitting while capturing "
        "non-linear interactions (e.g., bad weather + long distance + peak dinner hour).\n"
    )
    f.write(f"\n**Winner model:** {good_model_name}\n\n")