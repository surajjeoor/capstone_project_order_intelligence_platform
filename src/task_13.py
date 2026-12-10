import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from xgboost import XGBClassifier

# Assumes X_train, y_train, build_features, freq_counts, preprocess_tree, neg_pos_ratio
# are defined from Tasks 10–12.
from src.cancel_classifier_functions import (
                                            train_base,  
                                            freq_counts, 
                                            build_features,
                                            STAGE2_NUM_COLS,
                                            STAGE2_CAT_COLS, 
                                            train_y, 
                                         )
X_train=train_base
y_train=train_y
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

base_pipe = Pipeline([
    ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
    ("preprocess", preprocess_tree),
    ("model", XGBClassifier(
        scale_pos_weight=neg_pos_ratio,
        eval_metric="aucpr",
        random_state=42,
        n_jobs=-1,
    )),
])

param_distributions = {
    "model__n_estimators": [150, 250, 350, 500],
    "model__max_depth": [3, 4, 5, 6],
    "model__learning_rate": [0.02, 0.03, 0.05, 0.08],
    "model__min_child_weight": [5, 10, 20, 30],
    "model__subsample": [0.7, 0.8, 0.9],
    "model__colsample_bytree": [0.7, 0.8, 0.9],
    "model__reg_alpha": [0.0, 0.1, 1.0],
    "model__reg_lambda": [1.0, 5.0, 10.0],
}

search = RandomizedSearchCV(
    estimator=base_pipe,
    param_distributions=param_distributions,
    n_iter=25,
    scoring="average_precision",
    cv=cv,
    random_state=42,
    n_jobs=-1,
    refit=True,
)

search.fit(X_train, y_train)
best_pipe = search.best_estimator_

print("Best CV PR-AUC:", f"{search.best_score_:.4f}")
print("Best Params:", search.best_params_)

# 1. Uncalibrated out-of-fold probabilities
oof_uncal = cross_val_predict(best_pipe, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]

# 2. Platt scaling (sigmoid)
platt_clf = CalibratedClassifierCV(estimator=best_pipe, method="sigmoid", cv=cv, n_jobs=-1)
oof_platt = cross_val_predict(platt_clf, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]

# 3. Isotonic calibration
iso_clf = CalibratedClassifierCV(estimator=best_pipe, method="isotonic", cv=cv, n_jobs=-1)
oof_iso = cross_val_predict(iso_clf, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]

for label, probs in [
    ("Uncalibrated", oof_uncal),
    ("Platt (sigmoid)", oof_platt),
    ("Isotonic", oof_iso),
]:
    pr = average_precision_score(y_train, probs)
    brier = brier_score_loss(y_train, probs)
    print(f"{label:18s} | OOF PR-AUC: {pr:.4f} | OOF Brier Score: {brier:.4f}")

    oof_best_probs= min(iso_clf,oof_plat)