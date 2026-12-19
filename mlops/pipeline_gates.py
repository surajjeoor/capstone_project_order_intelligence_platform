import argparse
import json
from pathlib import Path
import sys
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, root_mean_squared_error

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

EXPECTED_FEATURE_COLS = [
    "restaurant_id",
    "order_ts",
    "city",
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather",
    "payment_mode",
    "promo_used",
]

ETA_TARGET = "delivery_time_min"
CANCEL_TARGET = "cancelled"


def _load_threshold(path: Path) -> float:
    data = json.loads(path.read_text(encoding="utf-8"))
    for key in ("threshold", "best_threshold", "optimal_threshold"):
        if key in data:
            return float(data[key])
    raise KeyError(f"No threshold key found in {path}")


def data_quality_gate(
    train_df: pd.DataFrame,
    eta_pipeline: Any,
    expected_feature_count: int = len(EXPECTED_FEATURE_COLS),
    min_minority_share: float = 0.05,
) -> tuple[bool, list[str]]:
    """Checks train.csv quality: imputation completeness, feature count, binary target, non-constant features, minority share."""
    reasons: list[str] = []

    missing_cols = [c for c in EXPECTED_FEATURE_COLS + [ETA_TARGET, CANCEL_TARGET] if c not in train_df.columns]
    if missing_cols:
        reasons.append(f"Missing required columns: {missing_cols}")
        return False, reasons

    X_raw = train_df[EXPECTED_FEATURE_COLS]
    if X_raw.shape[1] != expected_feature_count:
        reasons.append(f"Expected {expected_feature_count} features, got {X_raw.shape[1]}.")

    # Check zero missing values after the pipeline's preprocessing/imputation step
    try:
        preprocessor = eta_pipeline[:-1]
        X_transformed = preprocessor.transform(X_raw)
        if hasattr(X_transformed, "toarray"):
            X_arr = X_transformed.toarray()
        else:
            X_arr = np.asarray(X_transformed)
        if np.isnan(X_arr).any():
            reasons.append("Found NaN values after pipeline imputation/preprocessing.")
    except Exception as exc:
        reasons.append(f"Pipeline preprocessing check failed: {exc}")

    # Binary target check
    unique_targets = set(train_df[CANCEL_TARGET].dropna().unique().tolist())
    if not unique_targets.issubset({0, 1}) or len(unique_targets) != 2:
        reasons.append(f"Target '{CANCEL_TARGET}' is not strictly binary {{0, 1}}: found {sorted(unique_targets)}.")

    # Constant feature check on raw expected columns
    constant_cols = [c for c in EXPECTED_FEATURE_COLS if train_df[c].nunique(dropna=True) <= 1]
    if constant_cols:
        reasons.append(f"Constant feature column(s) detected: {constant_cols}.")

    # Minority-class share check (configurable for rare-event tasks)
    counts = train_df[CANCEL_TARGET].value_counts(normalize=True)
    minority_share = float(counts.min()) if not counts.empty else 0.0
    if minority_share < min_minority_share:
        reasons.append(
            f"Minority-class share ({minority_share:.4f}) is below threshold ({min_minority_share:.4f})."
        )

    return len(reasons) == 0, reasons


def model_gate(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    eta_pipeline: Any,
    cancel_pipeline: Any,
) -> tuple[bool, list[str], dict[str, Any]]:
    """Checks ETA test RMSE >= 30% below baseline, cancel PR-AUC >= 2x positive rate, and no NaN probabilities."""
    reasons: list[str] = []
    X_test = test_df[EXPECTED_FEATURE_COLS]
    y_eta_test = test_df[ETA_TARGET].to_numpy(dtype=float)
    y_cancel_test = test_df[CANCEL_TARGET].to_numpy(dtype=int)

    # ETA baseline (predict training mean) vs model RMSE
    baseline_pred = np.full_like(y_eta_test, fill_value=float(train_df[ETA_TARGET].mean()), dtype=float)
    baseline_rmse = float(root_mean_squared_error(y_eta_test, baseline_pred))
    eta_preds = np.asarray(eta_pipeline.predict(X_test), dtype=float)
    eta_rmse = float(root_mean_squared_error(y_eta_test, eta_preds))
    rmse_reduction = (baseline_rmse - eta_rmse) / baseline_rmse if baseline_rmse > 0 else 0.0

    if rmse_reduction < 0.30:
        reasons.append(
            f"ETA test RMSE reduction ({rmse_reduction:.2%}) is below required 30% "
            f"(model={eta_rmse:.4f}, baseline={baseline_rmse:.4f})."
        )

    # Cancel-risk PR-AUC >= 2x positive rate and no NaNs
    cancel_probs = np.asarray(cancel_pipeline.predict_proba(X_test)[:, 1], dtype=float)
    if np.isnan(cancel_probs).any():
        reasons.append("Cancel-risk predicted probabilities contain NaN values.")
        pr_auc = 0.0
    else:
        pr_auc = float(average_precision_score(y_cancel_test, cancel_probs))

    pos_rate = float(np.mean(y_cancel_test))
    min_pr_auc = 2.0 * pos_rate
    if pr_auc < min_pr_auc:
        reasons.append(
            f"Cancel-risk PR-AUC ({pr_auc:.4f}) is below 2x positive rate ({min_pr_auc:.4f})."
        )

    preds_cache = {
        "eta_preds": eta_preds,
        "cancel_probs": cancel_probs,
        "metrics": {
            "eta_baseline_rmse": round(baseline_rmse, 4),
            "eta_rmse": round(eta_rmse, 4),
            "eta_rmse_reduction": round(rmse_reduction, 4),
            "cancel_pos_rate": round(pos_rate, 4),
            "cancel_pr_auc": round(pr_auc, 4),
        },
    }
    return len(reasons) == 0, reasons, preds_cache


def output_gate(
    eta_preds: np.ndarray,
    cancel_probs: np.ndarray,
    threshold: float,
) -> tuple[bool, list[str]]:
    """Checks cancel-risk labels strictly in {0, 1} and all ETA predictions strictly positive (> 0)."""
    reasons: list[str] = []

    if np.isnan(eta_preds).any() or not np.all(eta_preds > 0):
        n_bad = int(np.sum(~(eta_preds > 0)))
        reasons.append(f"ETA predictions must all be positive (> 0); found {n_bad} non-positive/NaN value(s).")

    if np.isnan(cancel_probs).any():
        reasons.append("Cancel-risk probabilities contain NaN; cannot produce valid binary labels.")
    else:
        cancel_labels = (cancel_probs >= threshold).astype(int)
        unique_labels = set(np.unique(cancel_labels).tolist())
        if not unique_labels.issubset({0, 1}):
            reasons.append(f"Cancel-risk labels must be strictly in {{0, 1}}; got {sorted(unique_labels)}.")

    return len(reasons) == 0, reasons


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MLOps release gates.")
    parser.add_argument("--train-path", default="data/train.csv", help="Path to training CSV.")
    parser.add_argument("--test-path", default="data/test.csv", help="Path to test CSV.")
    parser.add_argument("--min-minority-share", type=float, default=0.05, help="Minimum minority class share.")
    args = parser.parse_args()

    train_df = pd.read_csv(args.train_path)
    test_df = pd.read_csv(args.test_path)
    eta_pipe = joblib.load("models/eta_pipeline.joblib")
    cancel_pipe = joblib.load("models/cancel_pipeline.joblib")
    threshold = _load_threshold(Path("models/cancel_threshold.json"))

    dq_ok, dq_reasons = data_quality_gate(
        train_df, eta_pipe, min_minority_share=args.min_minority_share
    )
    m_ok, m_reasons, cache = model_gate(train_df, test_df, eta_pipe, cancel_pipe)
    o_ok, o_reasons = output_gate(cache["eta_preds"], cache["cancel_probs"], threshold)

    print("=== Release Gates Summary ===")
    print(f"Data-Quality Gate: {'PASS' if dq_ok else 'FAIL'} | reasons={dq_reasons}")
    print(f"Model Gate:        {'PASS' if m_ok else 'FAIL'} | reasons={m_reasons} | metrics={cache['metrics']}")
    print(f"Output Gate:       {'PASS' if o_ok else 'FAIL'} | reasons={o_reasons}")

    if not (dq_ok and m_ok and o_ok):
        print("\n[EXIT 1] One or more release gates failed.")
        sys.exit(1)

    print("\n[EXIT 0] All release gates passed.")
    sys.exit(0)


if __name__ == "__main__":
    main()