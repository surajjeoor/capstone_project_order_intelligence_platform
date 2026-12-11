from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "data_sources"
DEFAULT_RESTAURANTS_PATH = DEFAULT_DATA_DIR / "restaurants.csv"
DEFAULT_TRAIN_PATH = DEFAULT_DATA_DIR / "train.csv"
DEFAULT_TEST_PATH = DEFAULT_DATA_DIR / "test.csv"
DEFAULT_PARTB_REPORT_PATH = PROJECT_ROOT / "reports" / "partB_eta_model.md"

NUMERIC_FEATURES: List[str] = [
    "items",
    "order_value_inr",
    "distance_km",
    "rider_load",
    "promo_used",
    "rating",
    "avg_prep_min",
    "price_tier",
    "order_hour",
    "is_peak_hour",
    "hour_sin",
    "hour_cos",
    "restaurant_order_freq",
    "dist_x_rain",
]

CATEGORICAL_FEATURES: List[str] = [
    "city",
    "weather",
    "payment_mode",
    "cuisine",
    "distance_bin",
]

ALL_MODEL_FEATURES: List[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

EXCLUDED_LEAKAGE_REGISTER: List[Dict[str, str]] = [
    {
        "Column": "order_id",
        "Status": "Excluded",
        "Known at Estimate Time?": "No",
        "Reason": "Arbitrary primary-key identifier created after order placement; carries no generalizable signal.",
    },
    {
        "Column": "customer_id",
        "Status": "Excluded",
        "Known at Estimate Time?": "Yes (ID only)",
        "Reason": "High-cardinality raw identifier; including it risks memorization/overfitting rather than learning generalizable patterns.",
    },
    {
        "Column": "restaurant_id",
        "Status": "Excluded (Encoded)",
        "Known at Estimate Time?": "Yes",
        "Reason": "Raw ID is excluded from direct encoding; replaced by training-set frequency (`restaurant_order_freq`) and joined restaurant attributes (`cuisine`, `rating`, `avg_prep_min`, `price_tier`).",
    },
    {
        "Column": "order_ts",
        "Status": "Excluded (Transformed)",
        "Known at Estimate Time?": "Yes",
        "Reason": "Raw timestamp string replaced by extracted `order_hour`, `is_peak_hour` (19-21), `hour_sin`, and `hour_cos`.",
    },
    {
        "Column": "prep_time_min",
        "Status": "Excluded",
        "Known at Estimate Time?": "No",
        "Reason": "Actual realized kitchen preparation duration for the specific order is only observed after cooking finishes, not when the pre-order ETA is shown. Restaurant baseline `avg_prep_min` is used instead.",
    },
    {
        "Column": "rider_load",
        "Status": "Kept",
        "Known at Estimate Time?": "Yes",
        "Reason": "Live active rider count/load in the dispatch zone is tracked in real time by the dispatch system when the ETA is displayed at checkout; Part E serving will supply it.",
    },
    {
        "Column": "delivery_time_min",
        "Status": "Excluded (Target)",
        "Known at Estimate Time?": "No",
        "Reason": "Target variable being predicted.",
    },
    {
        "Column": "cancelled",
        "Status": "Excluded",
        "Known at Estimate Time?": "No",
        "Reason": "Post-order outcome unknown at estimate time; severe target/outcome leakage.",
    },
    {
        "Column": "refund_issued",
        "Status": "Excluded",
        "Known at Estimate Time?": "No",
        "Reason": "Post-delivery/post-cancellation outcome unknown at estimate time; severe future leakage.",
    },
]


def compute_restaurant_freq_counts(train_df: pd.DataFrame) -> Dict[int, int]:
    """Compute restaurant order counts once from the training set only."""
    return {int(k): int(v) for k, v in train_df["restaurant_id"].value_counts().to_dict().items()}


def _load_restaurants(restaurants_path: Path = DEFAULT_RESTAURANTS_PATH) -> pd.DataFrame:
    """Load restaurant metadata needed for feature enrichment."""
    return pd.read_csv(
        restaurants_path,
        usecols=["restaurant_id", "cuisine", "rating", "avg_prep_min", "price_tier"],
    )


def build_features(
    df: pd.DataFrame,
    freq_counts: Optional[Dict[int, int]] = None,
    restaurants_path: Path = DEFAULT_RESTAURANTS_PATH,
) -> pd.DataFrame:
    """Build ETA features without target leakage.

    Steps:
    (a) Left-join `restaurants.csv` on `restaurant_id`.
    (b) Extract `order_hour` and `is_peak_hour` (19 to 21 inclusive) from `order_ts`.
    (c) Encode cyclical hour via `hour_sin` and `hour_cos`.
    (d) Frequency-encode `restaurant_id` using precomputed training `freq_counts` (absent -> 0).
    (e) Create interaction feature `dist_x_rain` (`distance_km` * rain indicator) and
        binned feature `distance_bin` from `distance_km`.
    """
    out = df.copy()
    counts = freq_counts or {}

    # (a) Join restaurants.csv (avoid duplicate columns if already merged)
    rest_cols = ["cuisine", "rating", "avg_prep_min", "price_tier"]
    missing_rest_cols = [c for c in rest_cols if c not in out.columns]
    if missing_rest_cols:
        restaurants = _load_restaurants(restaurants_path)
        cols_to_merge = ["restaurant_id"] + missing_rest_cols
        out = out.merge(restaurants[cols_to_merge], on="restaurant_id", how="left")

    # (b) Temporal hour and peak-hour flag (19 to 21 inclusive)
    ts = pd.to_datetime(out["order_ts"])
    out["order_hour"] = ts.dt.hour.astype(float)
    out["is_peak_hour"] = out["order_hour"].between(19, 21).astype(float)

    # (c) Cyclical hour encoding
    out["hour_sin"] = np.sin(2.0 * np.pi * out["order_hour"] / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * out["order_hour"] / 24.0)

    # (d) Frequency-encode restaurant_id from training-set counts (absent -> 0)
    out["restaurant_order_freq"] = (
        out["restaurant_id"].map(counts).fillna(0).astype(float)
    )

    # (e) Interaction feature (distance_km * rain indicator) & binned feature (distance_bin)
    rain_indicator = out["weather"].isin(["rain", "heavy_rain"]).astype(float)
    out["dist_x_rain"] = out["distance_km"].astype(float) * rain_indicator

    binned = pd.cut(
        out["distance_km"].astype(float),
        bins=[-np.inf, 2.0, 5.0, 10.0, np.inf],
        labels=["short", "medium", "long", "very_long"],
    )
    out["distance_bin"] = binned.astype("object")

    return out[ALL_MODEL_FEATURES]


def build_preprocessing_pipeline(
    freq_counts: Dict[int, int],
    linear_family: bool = True,
) -> Pipeline:
    """Create a scikit-learn preprocessing Pipeline with embedded feature engineering.

    For linear-family models, OneHotEncoder uses `drop="first"` so dummy columns
    never sum to 1 alongside the regression intercept (preventing rank deficiency).
    Tree-based models set `linear_family=False` to keep all one-hot categories.
    """
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    drop="first" if linear_family else None,
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )

    return Pipeline(
        steps=[
            (
                "features",
                FunctionTransformer(
                    build_features,
                    kw_args={"freq_counts": freq_counts},
                    validate=False,
                ),
            ),
            ("preprocessor", preprocessor),
        ]
    )


def verify_linear_design_rank(
    linear_pipeline: Pipeline, train_df: pd.DataFrame
) -> Tuple[int, int, Tuple[int, int]]:
    """Fit linear preprocessing on `train_df` and check full column rank with intercept."""
    X = linear_pipeline.fit_transform(train_df)
    if hasattr(X, "toarray"):
        X = X.toarray()
    X_with_intercept = np.column_stack([np.ones(len(X)), X])
    rank = int(np.linalg.matrix_rank(X_with_intercept))
    expected_cols = int(X.shape[1] + 1)
    return rank, expected_cols, (int(X.shape[0]), int(X.shape[1]))


def get_eta_validation_split(
    train_df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return the shared 80/20 ETA train/validation split of the training set."""
    eta_train, eta_val = train_test_split(
        train_df, test_size=test_size, random_state=random_state
    )
    return eta_train.reset_index(drop=True), eta_val.reset_index(drop=True)


def compute_mean_baseline(
    train_df: pd.DataFrame, test_df: pd.DataFrame, target_col: str = "delivery_time_min"
) -> Dict[str, float]:
    """Compute the training-mean baseline and its reporting-only test RMSE."""
    train_mean = float(train_df[target_col].mean())
    y_test = test_df[target_col].astype(float).to_numpy()
    preds = np.full(shape=len(y_test), fill_value=train_mean, dtype=float)
    baseline_test_rmse = float(root_mean_squared_error(y_test, preds))
    target_rmse_threshold = baseline_test_rmse * 0.70
    return {
        "train_mean": train_mean,
        "baseline_test_rmse": baseline_test_rmse,
        "target_rmse_threshold": target_rmse_threshold,
    }


def write_partB_framing_and_features_report(
    baseline_metrics: Dict[str, float],
    rank: int,
    expected_cols: int,
    matrix_shape: Tuple[int, int],
    feature_names: List[str],
    output_path: Path = DEFAULT_PARTB_REPORT_PATH,
) -> Path:
    """Write Part B problem framing, feature engineering summary, rank check, and leakage register."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    leakage_df = pd.DataFrame(EXCLUDED_LEAKAGE_REGISTER)
    rank_status = "PASS (Full column rank)" if rank == expected_cols else "FAIL (Rank-deficient)"

    content = f"""# Part B: Delivery-Time (ETA) Model — Problem Framing, Features & Leakage Audit

## 1. Problem Framing

- **Business Brief:** *"Show customers a delivery time they can trust."*
- **ML Problem Type:** Supervised tabular regression.
- **Target Variable:** `delivery_time_min` (continuous, measured in minutes).
- **Primary Evaluation Metric:** **RMSE** (Root Mean Squared Error, in minutes). RMSE is chosen because it expresses errors directly in minutes and penalizes large ETA misses more heavily than MAE, aligning directly with customer trust.
- **Baseline Model:** Constant predictor returning the training-set mean (`{baseline_metrics["train_mean"]:.4f} min`) for every order.
- **Baseline Test RMSE (reporting figure only, not used for any model selection or tuning decision):** `{baseline_metrics["baseline_test_rmse"]:.4f} min`
- **Success Criterion:** The final model must reduce test RMSE by **at least 30%** relative to the baseline (`<= {baseline_metrics["target_rmse_threshold"]:.4f} min`).

---

## 2. Feature Engineering & Preprocessing Pipeline (`src/features.py`)

Feature construction is encapsulated in `build_features(df, freq_counts)` and wrapped as the first step of every scikit-learn `Pipeline` via `FunctionTransformer(build_features, kw_args={{"freq_counts": freq_counts}})`:

- **(a) Restaurant Join:** Left-joins `data/data_sources/restaurants.csv` on `restaurant_id` to enrich each order with `cuisine`, `rating`, `avg_prep_min`, and `price_tier`.
- **(b) Temporal & Peak-Hour Features:** Extracts `order_hour` (`0-23`) and `is_peak_hour` (`1` for hours `19-21` inclusive, else `0`) from `order_ts`.
- **(c) Cyclical Hour Encoding:** Encodes `order_hour` with `hour_sin = sin(2 * pi * order_hour / 24)` and `hour_cos = cos(2 * pi * order_hour / 24)` to preserve midnight wrap-around continuity.
- **(d) Frequency Encoding (`restaurant_id`):** Maps each `restaurant_id` to its order count in the training set (`train["restaurant_id"].value_counts().to_dict()`), defaulting unseen IDs to `0`. Because these counts use **no target information** (`delivery_time_min` is never touched) and are frozen inside the `FunctionTransformer` `kw_args` of the saved pipeline, computing them once on the training set is leakage-free and never recomputed on test or serving data.
- **(e) Interaction & Binned Features:**
  - Interaction feature: `dist_x_rain = distance_km * 1(weather in {{"rain", "heavy_rain"}})` capturing the steeper distance penalty during rain.
  - Binned feature: `distance_bin` discretizing `distance_km` into `["short" (<=2), "medium" (2-5], "long" (5-10], "very_long" (>10)]`.

### Preprocessing & Linear-Family Rank Verification

- **Numeric pipeline ({len(NUMERIC_FEATURES)} features):** `SimpleImputer(strategy="median")` -> `StandardScaler()`.
- **Categorical pipeline ({len(CATEGORICAL_FEATURES)} features):** `SimpleImputer(strategy="most_frequent")` -> `OneHotEncoder(drop="first", handle_unknown="ignore")` for linear-family models (prevents dummy columns from summing to `1` alongside the intercept), or `drop=None` for tree-based models.
- **Full-Rank Verification (Training Design Matrix + Intercept):**
  - Preprocessed matrix shape `X`: `{matrix_shape[0]} rows x {matrix_shape[1]} columns`
  - `np.linalg.matrix_rank(np.column_stack([np.ones(len(X)), X]))`: **`{rank}`**
  - Expected full rank (`X.shape[1] + 1`): **`{expected_cols}`**
  - Status: **{rank_status}**
  - Transformed column count: `{len(feature_names)}`

---

## 3. Leakage Register (`orders.csv` Columns)

Every column in `orders.csv` that is excluded (or replaced via transformation) is documented below, including explicit reasoning for `prep_time_min` and `rider_load` at estimate time:

{leakage_df.to_markdown(index=False)}
"""
    output_path.write_text(content, encoding="utf-8")
    return output_path


if __name__ == "__main__":
    train_df = pd.read_csv(DEFAULT_TRAIN_PATH)
    test_df = pd.read_csv(DEFAULT_TEST_PATH)

    baseline_metrics = compute_mean_baseline(train_df, test_df)
    freq_counts = compute_restaurant_freq_counts(train_df)

    linear_prep = build_preprocessing_pipeline(freq_counts=freq_counts, linear_family=True)
    rank, expected_cols, matrix_shape = verify_linear_design_rank(linear_prep, train_df)
    feature_names = list(linear_prep.named_steps["preprocessor"].get_feature_names_out())

    print(f"Baseline train mean: {baseline_metrics['train_mean']:.4f} min")
    print(f"Baseline test RMSE (reporting only): {baseline_metrics['baseline_test_rmse']:.4f} min")
    print(f"Target RMSE (30% reduction): <= {baseline_metrics['target_rmse_threshold']:.4f} min")
    print(f"Linear design matrix rank (with intercept): {rank} | Expected (X.shape[1] + 1): {expected_cols}")
    assert rank == expected_cols, f"Rank deficiency detected: {rank} != {expected_cols}"

    report_path = write_partB_framing_and_features_report(
        baseline_metrics=baseline_metrics,
        rank=rank,
        expected_cols=expected_cols,
        matrix_shape=matrix_shape,
        feature_names=feature_names,
        output_path=DEFAULT_PARTB_REPORT_PATH,
    )
    print(f"Part B framing & feature audit saved to: {report_path}")
