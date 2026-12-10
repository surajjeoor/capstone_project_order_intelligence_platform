import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from src.cancel_classifier_functions import DEFAULT_PARTB_REPORT_PATH 
# Optional: import XGBoost and LightGBM (use whichever are installed in your environment)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

# Assumes X_train, y_train, build_features, freq_counts, STAGE2_NUM_COLS, STAGE2_CAT_COLS
# are defined from Tasks 10–11.

from src.cancel_classifier_functions import (
                                            train_base, 
                                            x_test_base, 
                                            freq_counts, 
                                            build_features,
                                            STAGE2_NUM_COLS,
                                            STAGE2_CAT_COLS, 
                                            train_y, 
                                            test_y )

# 1. Tree-specific preprocessor: keep all OHE categories (drop=None) and impute missing values
preprocess_tree = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), STAGE2_NUM_COLS),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(drop=None, handle_unknown="ignore")),
    ]), STAGE2_CAT_COLS),
])

# Compute positive class weight ratio for XGBoost (~14.4)
neg_pos_ratio = float((y_train == 0).sum() / (y_train == 1).sum())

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
        n_jobs=-1,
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
        n_jobs=-1,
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
        n_jobs=-1,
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
    pipe = Pipeline([
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("preprocess", preprocess_tree),
        ("model", clf),
    ])
    scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
    results_rows.append({
        "Model": name,
        "PR-AUC": f"{scores['test_pr_auc'].mean():.4f} ± {scores['test_pr_auc'].std():.4f}",
        "ROC-AUC": f"{scores['test_roc_auc'].mean():.4f} ± {scores['test_roc_auc'].std():.4f}",
        "F1 (0.5)": f"{scores['test_f1_default'].mean():.4f} ± {scores['test_f1_default'].std():.4f}",
        "_pr_mean": scores["test_pr_auc"].mean(),
    })

comparison_df = (
    pd.DataFrame(results_rows)
    .sort_values("_pr_mean", ascending=False)
    .drop(columns=["_pr_mean"])
)
output_path=DEFAULT_PARTB_REPORT_PATH

with open(output_path,"w",encoding=utf-8) as f:
    f.write("\n\n Comparison of the results of the models:\n")
    f.write(comparison_df.to_markdown(index=False))
    f.write("\n\n")
