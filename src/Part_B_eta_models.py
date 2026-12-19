from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
import joblib
import sklearn

from src.data_cleaning import print_df
from src.features import (
    CATEGORICAL_FEATURES,
    DEFAULT_PARTB_REPORT_PATH,
    DEFAULT_TEST_PATH,
    DEFAULT_TRAIN_PATH,
    NUMERIC_FEATURES,
    build_preprocessing_pipeline,
    compute_mean_baseline,
    compute_restaurant_freq_counts,
    get_eta_validation_split,
    verify_linear_design_rank,
    write_partB_framing_and_features_report,
)

TARGET_COL = "delivery_time_min"


def _extract_baseline_map(preprocessor) -> Dict[str, str]:
    """Return {feature_prefix: dropped_baseline_category} for OneHotEncoder(drop='first')."""
    encoder = preprocessor.named_transformers_["cat"].named_steps["encoder"]
    baseline_map: Dict[str, str] = {}
    for col, cats in zip(CATEGORICAL_FEATURES, encoder.categories_):
        baseline_map[col] = str(cats[0])
    return baseline_map


def _explain_linear_coefficient(
    feat_name: str,
    coef_val: float,
    scale_map: Dict[str, float],
    baseline_map: Dict[str, str],
) -> str:
    """Format a clear minute-based interpretation for a linear model coefficient."""
    if feat_name.startswith("num__"):
        raw_col = feat_name.removeprefix("num__")
        std_val = scale_map[raw_col]
        per_unit = coef_val / std_val if std_val != 0 else coef_val
        direction = "increases" if coef_val >= 0 else "decreases"
        return (
            f"1 SD (+{std_val:.2f}) in `{raw_col}` {direction} ETA by {abs(coef_val):.2f} min "
            f"(~{per_unit:+.2f} min per +1 unit of `{raw_col}`)."
        )
    if feat_name.startswith("cat__"):
        rest = feat_name.removeprefix("cat__")
        for col, base_cat in baseline_map.items():
            prefix = f"{col}_"
            if rest.startswith(prefix):
                cat_val = rest.removeprefix(prefix)
                direction = "higher" if coef_val >= 0 else "lower"
                return (
                    f"Difference vs. baseline `{col} = {base_cat}`: `{cat_val}` averages "
                    f"{abs(coef_val):.2f} min {direction} ({coef_val:+.2f} min)."
                )
    return f"Changes ETA by {coef_val:+.2f} min per unit."


def fit_linear_and_knn(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    freq_counts: Dict[int, int],
    seed: int = 42,
) -> Dict[str, Any]:
    """Fit LinearRegression and tune KNN (odd k from 3 to 31) via 5-fold CV."""
    cv = KFold(n_splits=5, shuffle=True, random_state=seed)
    y_train = train_df[TARGET_COL].astype(float)
    y_test = test_df[TARGET_COL].astype(float)

    # 1. Linear Regression
    lr_pipe = Pipeline(
        steps=[
            ("prep", build_preprocessing_pipeline(freq_counts, linear_family=True)),
            ("model", LinearRegression()),
        ]
    )
    lr_cv_scores = -cross_val_score(
        lr_pipe, train_df, y_train, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1
    )
    lr_pipe.fit(train_df, y_train)
    lr_test_rmse = float(root_mean_squared_error(y_test, lr_pipe.predict(test_df)))

    preprocessor = lr_pipe.named_steps["prep"].named_steps["preprocessor"]
    feature_names = list(preprocessor.get_feature_names_out())
    coefs = lr_pipe.named_steps["model"].coef_
    scaler = preprocessor.named_transformers_["num"].named_steps["scaler"]
    scale_map = {col: float(s) for col, s in zip(NUMERIC_FEATURES, scaler.scale_)}
    baseline_map = _extract_baseline_map(preprocessor)

    coef_df = pd.DataFrame(
        {
            "Feature": feature_names,
            "Coefficient (min)": coefs,
            "Abs Coef": np.abs(coefs),
        }
    ).sort_values("Abs Coef", ascending=False)

    top3_rows = []
    for row in coef_df.head(3).itertuples(index=False):
        top3_rows.append(
            {
                "Feature": row.Feature,
                "Coefficient (min)": round(float(row._1), 4),
                "Meaning in Minutes": _explain_linear_coefficient(
                    row.Feature, float(row._1), scale_map, baseline_map
                ),
            }
        )
    top3_coef_df = pd.DataFrame(top3_rows)

    # 2. KNN Regressor across odd k in [3..31]
    k_values = list(range(3, 32, 2))
    knn_rows = []
    for k in k_values:
        knn_pipe = Pipeline(
            steps=[
                ("prep", build_preprocessing_pipeline(freq_counts, linear_family=True)),
                ("model", KNeighborsRegressor(n_neighbors=k, n_jobs=-1)),
            ]
        )
        scores = -cross_val_score(
            knn_pipe, train_df, y_train, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1
        )
        knn_rows.append(
            {
                "k": k,
                "Mean 5-Fold CV RMSE (min)": round(float(scores.mean()), 4),
                "CV Std (min)": round(float(scores.std()), 4),
            }
        )
    knn_cv_df = pd.DataFrame(knn_rows)
    best_knn_row = knn_cv_df.loc[knn_cv_df["Mean 5-Fold CV RMSE (min)"].idxmin()]
    best_k = int(best_knn_row["k"])

    best_knn_pipe = Pipeline(
        steps=[
            ("prep", build_preprocessing_pipeline(freq_counts, linear_family=True)),
            ("model", KNeighborsRegressor(n_neighbors=best_k, n_jobs=-1)),
        ]
    )
    best_knn_pipe.fit(train_df, y_train)
    knn_test_rmse = float(root_mean_squared_error(y_test, best_knn_pipe.predict(test_df)))

    return {
        "lr_pipe":lr_pipe,
        "best_knn_pipe":best_knn_pipe,
        "lr_cv_rmse": float(lr_cv_scores.mean()),
        "lr_test_rmse": lr_test_rmse,
        "lr_intercept": float(lr_pipe.named_steps["model"].intercept_),
        "top3_coef_df": top3_coef_df,
        "baseline_map": baseline_map,
        "knn_cv_df": knn_cv_df,
        "best_k": best_k,
        "knn_cv_rmse": float(best_knn_row["Mean 5-Fold CV RMSE (min)"]),
        "knn_test_rmse": knn_test_rmse,
    }


def fit_regularized_models(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    freq_counts: Dict[int, int],
    seed: int = 42,
) -> Dict[str, Any]:
    """Fit Ridge, Lasso, and ElasticNet with 5-fold CV over a logarithmic alpha grid."""
    cv = KFold(n_splits=5, shuffle=True, random_state=seed)
    y_train = train_df[TARGET_COL].astype(float)
    y_test = test_df[TARGET_COL].astype(float)
    alphas = np.logspace(-4, 3, 15)  # 15 log-spaced penalty strengths: 1e-4 to 1e3

    results_rows = []

    # Ridge
    ridge_pipe = Pipeline(
        steps=[
            ("prep", build_preprocessing_pipeline(freq_counts, linear_family=True)),
            ("model", Ridge(random_state=seed)),
        ]
    )
    ridge_gs = GridSearchCV(
        ridge_pipe,
        param_grid={"model__alpha": alphas},
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    ridge_gs.fit(train_df, y_train)
    ridge_test_rmse = float(root_mean_squared_error(y_test, ridge_gs.predict(test_df)))
    results_rows.append(
        {
            "Model": "Ridge",
            "Best Hyperparameters": f"alpha={ridge_gs.best_params_['model__alpha']:.6g}",
            "Mean 5-Fold CV RMSE (min)": round(float(-ridge_gs.best_score_), 4),
            "Test RMSE (min, reporting)": round(ridge_test_rmse, 4),
        }
    )

    # Lasso
    lasso_pipe = Pipeline(
        steps=[
            ("prep", build_preprocessing_pipeline(freq_counts, linear_family=True)),
            ("model", Lasso(max_iter=20000, random_state=seed)),
        ]
    )
    lasso_gs = GridSearchCV(
        lasso_pipe,
        param_grid={"model__alpha": alphas},
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    lasso_gs.fit(train_df, y_train)
    lasso_test_rmse = float(root_mean_squared_error(y_test, lasso_gs.predict(test_df)))
    results_rows.append(
        {
            "Model": "Lasso",
            "Best Hyperparameters": f"alpha={lasso_gs.best_params_['model__alpha']:.6g}",
            "Mean 5-Fold CV RMSE (min)": round(float(-lasso_gs.best_score_), 4),
            "Test RMSE (min, reporting)": round(lasso_test_rmse, 4),
        }
    )

    # ElasticNet
    enet_pipe = Pipeline(
        steps=[
            ("prep", build_preprocessing_pipeline(freq_counts, linear_family=True)),
            ("model", ElasticNet(max_iter=20000, random_state=seed)),
        ]
    )
    enet_gs = GridSearchCV(
        enet_pipe,
        param_grid={"model__alpha": alphas, "model__l1_ratio": [0.1, 0.5, 0.9]},
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    enet_gs.fit(train_df, y_train)
    enet_test_rmse = float(root_mean_squared_error(y_test, enet_gs.predict(test_df)))
    results_rows.append(
        {
            "Model": "ElasticNet",
            "Best Hyperparameters": (
                f"alpha={enet_gs.best_params_['model__alpha']:.6g}, "
                f"l1_ratio={enet_gs.best_params_['model__l1_ratio']}"
            ),
            "Mean 5-Fold CV RMSE (min)": round(float(-enet_gs.best_score_), 4),
            "Test RMSE (min, reporting)": round(enet_test_rmse, 4),
        }
    )

    # Inspect exact zeros in the chosen Lasso model
    best_lasso = lasso_gs.best_estimator_
    lasso_prep = best_lasso.named_steps["prep"].named_steps["preprocessor"]
    lasso_features = list(lasso_prep.get_feature_names_out())
    lasso_coefs = best_lasso.named_steps["model"].coef_
    baseline_map = _extract_baseline_map(lasso_prep)

    zero_rows = []
    for fname, coef in zip(lasso_features, lasso_coefs):
        if coef == 0.0:
            note = "Continuous/binary feature shrunk to 0"
            if fname.startswith("cat__"):
                rest = fname.removeprefix("cat__")
                for col, base_cat in baseline_map.items():
                    if rest.startswith(f"{col}_"):
                        note = f"No different from baseline `{col} = {base_cat}`"
                        break
            zero_rows.append({"Zeroed Feature": fname, "Interpretation": note})

    return {
        "alphas": alphas,
        "reg_summary_df": pd.DataFrame(results_rows),
        "lasso_best_alpha": float(lasso_gs.best_params_["model__alpha"]),
        "lasso_zero_count": len(zero_rows),
        "lasso_total_features": len(lasso_features),
        "lasso_zero_df": pd.DataFrame(zero_rows),
        "best_models": {
            "ridge": ridge_gs.best_estimator_,
            "lasso": lasso_gs.best_estimator_,
            "elastic_net": enet_gs.best_estimator_,
        },
    }


def fit_tree_ensembles(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    freq_counts: Dict[int, int],
    seed: int = 42,
) -> Dict[str, Any]:
    """Fit RandomForest (with OOB) and XGBoost (with early stopping) on the shared 80/20 ETA split."""
    eta_train, eta_val = get_eta_validation_split(train_df, test_size=0.2, random_state=seed)
    y_eta_train = eta_train[TARGET_COL].astype(float).to_numpy()
    y_eta_val = eta_val[TARGET_COL].astype(float).to_numpy()
    y_test = test_df[TARGET_COL].astype(float).to_numpy()

    tree_prep = build_preprocessing_pipeline(freq_counts=freq_counts, linear_family=False)
    X_eta_train = tree_prep.fit_transform(eta_train)
    X_eta_val = tree_prep.transform(eta_val)
    X_test = tree_prep.transform(test_df)
    feature_names = list(tree_prep.named_steps["preprocessor"].get_feature_names_out())

    # 1. Random Forest with OOB scoring on the 80% split
    rf = RandomForestRegressor(
        n_estimators=300,
        oob_score=True,
        random_state=seed,
        n_jobs=-1,
    )
    rf.fit(X_eta_train, y_eta_train)
    rf_val_preds = rf.predict(X_eta_val)
    rf_test_preds = rf.predict(X_test)

    rf_oob_r2 = float(rf.oob_score_)
    rf_val_r2 = float(r2_score(y_eta_val, rf_val_preds))
    rf_test_r2 = float(r2_score(y_test, rf_test_preds))
    rf_val_rmse = float(root_mean_squared_error(y_eta_val, rf_val_preds))
    rf_test_rmse = float(root_mean_squared_error(y_test, rf_test_preds))

    # Feature importance: (a) impurity-based, (b) permutation on validation split
    imp_df = (
        pd.DataFrame(
            {
                "Feature": feature_names,
                "Impurity Importance": np.round(rf.feature_importances_, 6),
            }
        )
        .sort_values("Impurity Importance", ascending=False)
        .head(5)
        .reset_index(drop=True)
    )

    perm = permutation_importance(
        rf,
        X_eta_val,
        y_eta_val,
        n_repeats=10,
        random_state=seed,
        scoring="r2",
        n_jobs=-1,
    )
    perm_df = (
        pd.DataFrame(
            {
                "Feature": feature_names,
                "Permutation Importance (R2 drop)": np.round(perm.importances_mean, 6),
                "Std": np.round(perm.importances_std, 6),
            }
        )
        .sort_values("Permutation Importance (R2 drop)", ascending=False)
        .head(5)
        .reset_index(drop=True)
    )

    # 2. XGBoost with early stopping evaluated on the same ETA validation split (not inside CV)
    xgb_model = XGBRegressor(
        n_estimators=2000,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        early_stopping_rounds=50,
        eval_metric="rmse",
        random_state=seed,
        n_jobs=-1,
    )
    xgb_model.fit(
        X_eta_train,
        y_eta_train,
        eval_set=[(X_eta_val, y_eta_val)],
        verbose=False,
    )
    xgb_val_preds = xgb_model.predict(X_eta_val)
    xgb_test_preds = xgb_model.predict(X_test)

    xgb_best_iter = int(xgb_model.best_iteration)
    xgb_val_rmse = float(root_mean_squared_error(y_eta_val, xgb_val_preds))
    xgb_val_r2 = float(r2_score(y_eta_val, xgb_val_preds))
    xgb_test_rmse = float(root_mean_squared_error(y_test, xgb_test_preds))
    xgb_test_r2 = float(r2_score(y_test, xgb_test_preds))

    rf_pipe = Pipeline([("prep", tree_prep), ("model", rf)])
    xgb_pipe = Pipeline([("prep", tree_prep), ("model", xgb_model)])

    return {
        "eta_train_n": len(eta_train),
        "eta_val_n": len(eta_val),
        "rf_oob_r2": rf_oob_r2,
        "rf_val_r2": rf_val_r2,
        "rf_test_r2": rf_test_r2,
        "rf_val_rmse": rf_val_rmse,
        "rf_test_rmse": rf_test_rmse,
        "rf_imp_top5": imp_df,
        "rf_perm_top5": perm_df,
        "xgb_best_iter": xgb_best_iter,
        "xgb_val_rmse": xgb_val_rmse,
        "xgb_val_r2": xgb_val_r2,
        "xgb_test_rmse": xgb_test_rmse,
        "xgb_test_r2": xgb_test_r2,
        "rf_pipe": rf_pipe,
        "xgb_pipe": xgb_pipe,
    }


def append_models_to_partB_report(
    baseline_metrics: Dict[str, float],
    lin_knn: Dict[str, Any],
    reg: Dict[str, Any],
    trees: Dict[str, Any],
    report_path: Path = DEFAULT_PARTB_REPORT_PATH,
) -> Path:
    """Append Sections 4-6 (Linear/KNN, Regularisation, Tree Ensembles) to Part B report."""
    lasso_zero_md = (
        reg["lasso_zero_df"].to_markdown(index=False)
        if not reg["lasso_zero_df"].empty
        else "_No coefficients were shrunk exactly to zero at the selected alpha._"
    )

    rf_comparison_df = pd.DataFrame(
        [
            {
                "Split": "Out-of-Bag (80% ETA train)",
                "R-squared": round(trees["rf_oob_r2"], 4),
                "RMSE (min)": "N/A",
            },
            {
                "Split": "ETA Validation Split (20% of train)",
                "R-squared": round(trees["rf_val_r2"], 4),
                "RMSE (min)": round(trees["rf_val_rmse"], 4),
            },
            {
                "Split": "Test Set (reporting only)",
                "R-squared": round(trees["rf_test_r2"], 4),
                "RMSE (min)": round(trees["rf_test_rmse"], 4),
            },
        ]
    )

    xgb_comparison_df = pd.DataFrame(
        [
            {
                "Model": f"XGBRegressor (best_iteration={trees['xgb_best_iter']})",
                "ETA Val RMSE (min)": round(trees["xgb_val_rmse"], 4),
                "ETA Val R2": round(trees["xgb_val_r2"], 4),
                "Test RMSE (min, reporting)": round(trees["xgb_test_rmse"], 4),
                "Test R2 (reporting)": round(trees["xgb_test_r2"], 4),
            }
        ]
    )

    all_models_df = pd.DataFrame(
        [
            {
                "Model": "Baseline (Train Mean)",
                "Validation / CV RMSE (min)": "N/A",
                "Test RMSE (min, reporting)": round(baseline_metrics["baseline_test_rmse"], 4),
                "Meets >=30% Reduction Criterion?": "Baseline",
            },
            {
                "Model": "Linear Regression",
                "Validation / CV RMSE (min)": f"{lin_knn['lr_cv_rmse']:.4f} (5-fold CV)",
                "Test RMSE (min, reporting)": round(lin_knn["lr_test_rmse"], 4),
                "Meets >=30% Reduction Criterion?": "Yes" if lin_knn["lr_test_rmse"] <= baseline_metrics["target_rmse_threshold"] else "No",
            },
            {
                "Model": f"KNN Regressor (k={lin_knn['best_k']})",
                "Validation / CV RMSE (min)": f"{lin_knn['knn_cv_rmse']:.4f} (5-fold CV)",
                "Test RMSE (min, reporting)": round(lin_knn["knn_test_rmse"], 4),
                "Meets >=30% Reduction Criterion?": "Yes" if lin_knn["knn_test_rmse"] <= baseline_metrics["target_rmse_threshold"] else "No",
            },
            *[
                {
                    "Model": row["Model"],
                    "Validation / CV RMSE (min)": f"{row['Mean 5-Fold CV RMSE (min)']:.4f} (5-fold CV)",
                    "Test RMSE (min, reporting)": row["Test RMSE (min, reporting)"],
                    "Meets >=30% Reduction Criterion?": "Yes" if row["Test RMSE (min, reporting)"] <= baseline_metrics["target_rmse_threshold"] else "No",
                }
                for _, row in reg["reg_summary_df"].iterrows()
            ],
            {
                "Model": "Random Forest (OOB, 300 trees)",
                "Validation / CV RMSE (min)": f"{trees['rf_val_rmse']:.4f} (20% val)",
                "Test RMSE (min, reporting)": round(trees["rf_test_rmse"], 4),
                "Meets >=30% Reduction Criterion?": "Yes" if trees["rf_test_rmse"] <= baseline_metrics["target_rmse_threshold"] else "No",
            },
            {
                "Model": f"XGBoost (early stopping @ iter {trees['xgb_best_iter']})",
                "Validation / CV RMSE (min)": f"{trees['xgb_val_rmse']:.4f} (20% val)",
                "Test RMSE (min, reporting)": round(trees["xgb_test_rmse"], 4),
                "Meets >=30% Reduction Criterion?": "Yes" if trees["xgb_test_rmse"] <= baseline_metrics["target_rmse_threshold"] else "No",
            },
        ]
    )

    addition = f"""
---

## 4. Linear & Distance-Based Models

- **Linear Regression:** 5-fold CV RMSE = `{lin_knn["lr_cv_rmse"]:.4f} min`, Test RMSE (reporting) = `{lin_knn["lr_test_rmse"]:.4f} min` (intercept = `{lin_knn["lr_intercept"]:.4f} min`).
- **KNN Regressor (scaled features, 5-fold CV with `shuffle=True, random_state=42`):** Best `k = {lin_knn["best_k"]}` with mean CV RMSE = `{lin_knn["knn_cv_rmse"]:.4f} min` and Test RMSE (reporting) = `{lin_knn["knn_test_rmse"]:.4f} min`.

### Linear Regression — Top 3 Largest Coefficients (by Absolute Value)

Dropped baseline categories for `OneHotEncoder(drop="first")`: {lin_knn["baseline_map"]}.

{lin_knn["top3_coef_df"].to_markdown(index=False)}

### KNN Regressor — 5-Fold Mean CV RMSE by `k` (Odd `3` to `31`)

{lin_knn["knn_cv_df"].to_markdown(index=False)}

---

## 5. Regularisation (Ridge, Lasso, ElasticNet)

Tuned via 5-fold CV (`KFold(n_splits=5, shuffle=True, random_state=42)`) over a 15-point logarithmic penalty grid `np.logspace(-4, 3, 15)` (`0.0001` to `1000`):

{reg["reg_summary_df"].to_markdown(index=False)}

### Lasso Feature Sparsity (`alpha = {reg["lasso_best_alpha"]:.6g}`)

- **Exact zero coefficients:** `{reg["lasso_zero_count"]}` out of `{reg["lasso_total_features"]}` features.

{lasso_zero_md}

- **Why Lasso zeroes coefficients while Ridge does not:** Lasso's $L_1$ penalty ($\\lambda \\sum |\\beta_j|$) forms a diamond-shaped constraint region with sharp corners on the coordinate axes (and has a non-vanishing subgradient $\\pm\\lambda$ at $\\beta_j = 0$), so optimal solutions frequently land directly on an axis where $\\beta_j = 0$; by contrast, Ridge's $L_2$ penalty ($\\lambda \\sum \\beta_j^2$) forms a smooth hypersphere whose gradient $2\\lambda\\beta_j$ approaches zero as $\\beta_j \\to 0$, shrinking coefficients smoothly toward zero without reaching exact zero.

---

## 6. Tree Ensembles (Shared 80/20 ETA Validation Split)

Reused `get_eta_validation_split(train, test_size=0.2, random_state=42)` (`{trees["eta_train_n"]}` ETA-train rows / `{trees["eta_val_n"]}` ETA-validation rows) with full one-hot encoding (`drop=None`).

### Random Forest Regressor (OOB Enabled)

{rf_comparison_df.to_markdown(index=False)}

#### Top 5 Most Important Features — Impurity-Based vs. Permutation Importance

{trees["rf_imp_top5"].to_markdown(index=False)}

{trees["rf_perm_top5"].to_markdown(index=False)}

- **Why impurity-based and permutation importance may disagree:** Impurity-based importance is computed on training splits and is biased toward high-cardinality or continuous features with many split points, whereas permutation importance measures the actual out-of-sample $R^2$ drop on the validation split and distributes/reduces credit when correlated features act as substitutes.

### XGBoost Regressor (Early Stopping on Validation Split Only)

*(Note: `early_stopping_rounds=50` was set only on this validation-split fit and omitted from any CV estimator because CV folds do not carry an external `eval_set`.)*

- **Best Iteration:** `{trees["xgb_best_iter"]}`

{xgb_comparison_df.to_markdown(index=False)}

---

## 7. Model Comparison Summary

Target RMSE threshold (`<= 70%` of baseline test RMSE `{baseline_metrics["baseline_test_rmse"]:.4f} min`): **`<= {baseline_metrics["target_rmse_threshold"]:.4f} min`**.

{all_models_df.to_markdown(index=False)}
"""
    with report_path.open("a", encoding="utf-8") as f:
        f.write(addition)
    return report_path


if __name__ == "__main__":
    train_df = pd.read_csv(DEFAULT_TRAIN_PATH)
    test_df = pd.read_csv(DEFAULT_TEST_PATH)

    baseline_metrics = compute_mean_baseline(train_df, test_df)
    freq_counts = compute_restaurant_freq_counts(train_df)

    linear_prep = build_preprocessing_pipeline(freq_counts=freq_counts, linear_family=True)
    rank, expected_cols, matrix_shape = verify_linear_design_rank(linear_prep, train_df)
    feature_names = list(linear_prep.named_steps["preprocessor"].get_feature_names_out())
    assert rank == expected_cols, f"Rank deficiency detected: {rank} != {expected_cols}"

    write_partB_framing_and_features_report(
        baseline_metrics=baseline_metrics,
        rank=rank,
        expected_cols=expected_cols,
        matrix_shape=matrix_shape,
        feature_names=feature_names,
        output_path=DEFAULT_PARTB_REPORT_PATH,
    )

    lin_knn = fit_linear_and_knn(train_df, test_df, freq_counts)
    reg = fit_regularized_models(train_df, test_df, freq_counts)
    trees = fit_tree_ensembles(train_df, test_df, freq_counts)

    append_models_to_partB_report(
        baseline_metrics=baseline_metrics,
        lin_knn=lin_knn,
        reg=reg,
        trees=trees,
        report_path=DEFAULT_PARTB_REPORT_PATH,
    )

    print_df(lin_knn["top3_coef_df"], n=5, title="Linear Regression Top 3 Coefficients")
    print_df(reg["reg_summary_df"], n=5, title="Regularized Models (5-Fold CV)")
    print(
        f"Lasso zeroed {reg['lasso_zero_count']}/{reg['lasso_total_features']} "
        f"coefficients at alpha={reg['lasso_best_alpha']:.6g}"
    )
    print(
        f"RandomForest OOB R2={trees['rf_oob_r2']:.4f} | "
        f"Val R2={trees['rf_val_r2']:.4f} | Test R2={trees['rf_test_r2']:.4f}"
    )
    print(
        f"XGBoost best_iteration={trees['xgb_best_iter']} | "
        f"Val RMSE={trees['xgb_val_rmse']:.4f} | Test RMSE={trees['xgb_test_rmse']:.4f}"
    )
    print(f"Full Part B report written to: {DEFAULT_PARTB_REPORT_PATH}")

#save all models in the form of joblib
joblib.dump(lin_knn, "lin_knn.joblib")
joblib.dump(reg, "reg.joblib")
joblib.dump(trees, "trees.joblib")

eta_bundle = {
    "schema_version": 1,
    "target_col": TARGET_COL,
    "feature_cols": list(train_df.columns.drop(TARGET_COL, errors="ignore")),
    "freq_counts": freq_counts,
    "sklearn_version": sklearn.__version__,
    "models": {
        "linear_regression": lin_knn["lr_pipe"],
        "knn": lin_knn["best_knn_pipe"],
        "ridge": reg["best_models"]["ridge"],
        "lasso": reg["best_models"]["lasso"],
        "elastic_net": reg["best_models"]["elastic_net"],
        "random_forest": trees["rf_pipe"],   # prep + rf wrapped as a Pipeline
        "xgboost": trees["xgb_pipe"],         # prep + xgb wrapped as a Pipeline
    },
    "metrics_summary": {
        "lin_knn": {k: v for k, v in lin_knn.items() if not k.endswith("_pipe") and not k.endswith("_df")},
        "reg": {k: v for k, v in reg.items() if k != "best_models" and not k.endswith("_df")},
        "trees": {k: v for k, v in trees.items() if not k.endswith("_pipe") and not k.endswith("_df")},
    },
}

joblib.dump(eta_bundle, "models/eta_bundle.joblib", compress=3)

