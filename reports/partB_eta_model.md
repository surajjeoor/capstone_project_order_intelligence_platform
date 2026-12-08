# Part B: Delivery-Time (ETA) Model — Problem Framing, Features & Leakage Audit

## 1. Problem Framing

- **Business Brief:** *"Show customers a delivery time they can trust."*
- **ML Problem Type:** Supervised tabular regression.
- **Target Variable:** `delivery_time_min` (continuous, measured in minutes).
- **Primary Evaluation Metric:** **RMSE** (Root Mean Squared Error, in minutes). RMSE is chosen because it expresses errors directly in minutes and penalizes large ETA misses more heavily than MAE, aligning directly with customer trust.
- **Baseline Model:** Constant predictor returning the training-set mean (`53.9671 min`) for every order.
- **Baseline Test RMSE (reporting figure only, not used for any model selection or tuning decision):** `14.6338 min`
- **Success Criterion:** The final model must reduce test RMSE by **at least 30%** relative to the baseline (`<= 10.2436 min`).

---

## 2. Feature Engineering & Preprocessing Pipeline (`src/features.py`)

Feature construction is encapsulated in `build_features(df, freq_counts)` and wrapped as the first step of every scikit-learn `Pipeline` via `FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})`:

- **(a) Restaurant Join:** Left-joins `data/data_sources/restaurants.csv` on `restaurant_id` to enrich each order with `cuisine`, `rating`, `avg_prep_min`, and `price_tier`.
- **(b) Temporal & Peak-Hour Features:** Extracts `order_hour` (`0-23`) and `is_peak_hour` (`1` for hours `19-21` inclusive, else `0`) from `order_ts`.
- **(c) Cyclical Hour Encoding:** Encodes `order_hour` with `hour_sin = sin(2 * pi * order_hour / 24)` and `hour_cos = cos(2 * pi * order_hour / 24)` to preserve midnight wrap-around continuity.
- **(d) Frequency Encoding (`restaurant_id`):** Maps each `restaurant_id` to its order count in the training set (`train["restaurant_id"].value_counts().to_dict()`), defaulting unseen IDs to `0`. Because these counts use **no target information** (`delivery_time_min` is never touched) and are frozen inside the `FunctionTransformer` `kw_args` of the saved pipeline, computing them once on the training set is leakage-free and never recomputed on test or serving data.
- **(e) Interaction & Binned Features:**
  - Interaction feature: `dist_x_rain = distance_km * 1(weather in {"rain", "heavy_rain"})` capturing the steeper distance penalty during rain.
  - Binned feature: `distance_bin` discretizing `distance_km` into `["short" (<=2), "medium" (2-5], "long" (5-10], "very_long" (>10)]`.

### Preprocessing & Linear-Family Rank Verification

- **Numeric pipeline (14 features):** `SimpleImputer(strategy="median")` -> `StandardScaler()`.
- **Categorical pipeline (5 features):** `SimpleImputer(strategy="most_frequent")` -> `OneHotEncoder(drop="first", handle_unknown="ignore")` for linear-family models (prevents dummy columns from summing to `1` alongside the intercept), or `drop=None` for tree-based models.
- **Full-Rank Verification (Training Design Matrix + Intercept):**
  - Preprocessed matrix shape `X`: `9184 rows x 31 columns`
  - `np.linalg.matrix_rank(np.column_stack([np.ones(len(X)), X]))`: **`32`**
  - Expected full rank (`X.shape[1] + 1`): **`32`**
  - Status: **PASS (Full column rank)**
  - Transformed column count: `31`

---

## 3. Leakage Register (`orders.csv` Columns)

Every column in `orders.csv` that is excluded (or replaced via transformation) is documented below, including explicit reasoning for `prep_time_min` and `rider_load` at estimate time:

| Column            | Status                 | Known at Estimate Time?   | Reason                                                                                                                                                                                                |
|:------------------|:-----------------------|:--------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| order_id          | Excluded               | No                        | Arbitrary primary-key identifier created after order placement; carries no generalizable signal.                                                                                                      |
| customer_id       | Excluded               | Yes (ID only)             | High-cardinality raw identifier; including it risks memorization/overfitting rather than learning generalizable patterns.                                                                             |
| restaurant_id     | Excluded (Encoded)     | Yes                       | Raw ID is excluded from direct encoding; replaced by training-set frequency (`restaurant_order_freq`) and joined restaurant attributes (`cuisine`, `rating`, `avg_prep_min`, `price_tier`).           |
| order_ts          | Excluded (Transformed) | Yes                       | Raw timestamp string replaced by extracted `order_hour`, `is_peak_hour` (19-21), `hour_sin`, and `hour_cos`.                                                                                          |
| prep_time_min     | Excluded               | No                        | Actual realized kitchen preparation duration for the specific order is only observed after cooking finishes, not when the pre-order ETA is shown. Restaurant baseline `avg_prep_min` is used instead. |
| rider_load        | Kept                   | Yes                       | Live active rider count/load in the dispatch zone is tracked in real time by the dispatch system when the ETA is displayed at checkout; Part E serving will supply it.                                |
| delivery_time_min | Excluded (Target)      | No                        | Target variable being predicted.                                                                                                                                                                      |
| cancelled         | Excluded               | No                        | Post-order outcome unknown at estimate time; severe target/outcome leakage.                                                                                                                           |
| refund_issued     | Excluded               | No                        | Post-delivery/post-cancellation outcome unknown at estimate time; severe future leakage.                                                                                                              |

---

## 4. Linear & Distance-Based Models

- **Linear Regression:** 5-fold CV RMSE = `4.9685 min`, Test RMSE (reporting) = `4.9856 min` (intercept = `51.7014 min`).
- **KNN Regressor (scaled features, 5-fold CV with `shuffle=True, random_state=42`):** Best `k = 13` with mean CV RMSE = `7.0771 min` and Test RMSE (reporting) = `7.0054 min`.

### Linear Regression — Top 3 Largest Coefficients (by Absolute Value)

Dropped baseline categories for `OneHotEncoder(drop="first")`: {'city': 'Bengaluru', 'weather': 'clear', 'payment_mode': 'card', 'cuisine': 'Biryani', 'distance_bin': 'long'}.

| Feature                 |   Coefficient (min) | Meaning in Minutes                                                                                  |
|:------------------------|--------------------:|:----------------------------------------------------------------------------------------------------|
| cat__weather_heavy_rain |             13.6923 | Difference vs. baseline `weather = clear`: `heavy_rain` averages 13.69 min higher (+13.69 min).     |
| num__distance_km        |             11.6441 | 1 SD (+2.77) in `distance_km` increases ETA by 11.64 min (~+4.20 min per +1 unit of `distance_km`). |
| cat__weather_rain       |              5.6717 | Difference vs. baseline `weather = clear`: `rain` averages 5.67 min higher (+5.67 min).             |

### KNN Regressor — 5-Fold Mean CV RMSE by `k` (Odd `3` to `31`)

|   k |   Mean 5-Fold CV RMSE (min) |   CV Std (min) |
|----:|----------------------------:|---------------:|
|   3 |                      7.6114 |         0.0696 |
|   5 |                      7.2895 |         0.092  |
|   7 |                      7.1555 |         0.1041 |
|   9 |                      7.0968 |         0.1578 |
|  11 |                      7.0828 |         0.1345 |
|  13 |                      7.0771 |         0.1396 |
|  15 |                      7.0798 |         0.1511 |
|  17 |                      7.0861 |         0.1573 |
|  19 |                      7.1024 |         0.1682 |
|  21 |                      7.1215 |         0.1534 |
|  23 |                      7.1532 |         0.1543 |
|  25 |                      7.1671 |         0.165  |
|  27 |                      7.1908 |         0.1744 |
|  29 |                      7.2228 |         0.174  |
|  31 |                      7.246  |         0.1799 |

---

## 5. Regularisation (Ridge, Lasso, ElasticNet)

Tuned via 5-fold CV (`KFold(n_splits=5, shuffle=True, random_state=42)`) over a 15-point logarithmic penalty grid `np.logspace(-4, 3, 15)` (`0.0001` to `1000`):

| Model      | Best Hyperparameters     |   Mean 5-Fold CV RMSE (min) |   Test RMSE (min, reporting) |
|:-----------|:-------------------------|----------------------------:|-----------------------------:|
| Ridge      | alpha=1                  |                      4.9685 |                       4.9858 |
| Lasso      | alpha=0.01               |                      4.9651 |                       4.9861 |
| ElasticNet | alpha=0.01, l1_ratio=0.9 |                      4.9668 |                       4.9888 |

### Lasso Feature Sparsity (`alpha = 0.01`)

- **Exact zero coefficients:** `9` out of `31` features.

| Zeroed Feature             | Interpretation                                   |
|:---------------------------|:-------------------------------------------------|
| num__order_hour            | Continuous/binary feature shrunk to 0            |
| num__restaurant_order_freq | Continuous/binary feature shrunk to 0            |
| cat__city_Mumbai           | No different from baseline `city = Bengaluru`    |
| cat__payment_mode_upi      | No different from baseline `payment_mode = card` |
| cat__payment_mode_wallet   | No different from baseline `payment_mode = card` |
| cat__cuisine_Chinese       | No different from baseline `cuisine = Biryani`   |
| cat__cuisine_Desserts      | No different from baseline `cuisine = Biryani`   |
| cat__cuisine_South Indian  | No different from baseline `cuisine = Biryani`   |
| cat__distance_bin_medium   | No different from baseline `distance_bin = long` |

- **Why Lasso zeroes coefficients while Ridge does not:** Lasso's $L_1$ penalty ($\lambda \sum |\beta_j|$) forms a diamond-shaped constraint region with sharp corners on the coordinate axes (and has a non-vanishing subgradient $\pm\lambda$ at $\beta_j = 0$), so optimal solutions frequently land directly on an axis where $\beta_j = 0$; by contrast, Ridge's $L_2$ penalty ($\lambda \sum \beta_j^2$) forms a smooth hypersphere whose gradient $2\lambda\beta_j$ approaches zero as $\beta_j \to 0$, shrinking coefficients smoothly toward zero without reaching exact zero.

---

## 6. Tree Ensembles (Shared 80/20 ETA Validation Split)

Reused `get_eta_validation_split(train, test_size=0.2, random_state=42)` (`7347` ETA-train rows / `1837` ETA-validation rows) with full one-hot encoding (`drop=None`).

### Random Forest Regressor (OOB Enabled)

| Split                               |   R-squared | RMSE (min)   |
|:------------------------------------|------------:|:-------------|
| Out-of-Bag (80% ETA train)          |      0.8621 | N/A          |
| ETA Validation Split (20% of train) |      0.8557 | 5.4494       |
| Test Set (reporting only)           |      0.8596 | 5.4823       |

#### Top 5 Most Important Features — Impurity-Based vs. Permutation Importance

| Feature           |   Impurity Importance |
|:------------------|----------------------:|
| num__distance_km  |              0.652616 |
| num__avg_prep_min |              0.116651 |
| num__dist_x_rain  |              0.066987 |
| num__rider_load   |              0.029933 |
| num__is_peak_hour |              0.024848 |

| Feature           |   Permutation Importance (R2 drop) |      Std |
|:------------------|-----------------------------------:|---------:|
| num__distance_km  |                           1.13345  | 0.032972 |
| num__avg_prep_min |                           0.215743 | 0.013075 |
| num__dist_x_rain  |                           0.117138 | 0.003681 |
| num__is_peak_hour |                           0.044972 | 0.003219 |
| num__rider_load   |                           0.039437 | 0.002591 |

- **Why impurity-based and permutation importance may disagree:** Impurity-based importance is computed on training splits and is biased toward high-cardinality or continuous features with many split points, whereas permutation importance measures the actual out-of-sample $R^2$ drop on the validation split and distributes/reduces credit when correlated features act as substitutes.

### XGBoost Regressor (Early Stopping on Validation Split Only)

*(Note: `early_stopping_rounds=50` was set only on this validation-split fit and omitted from any CV estimator because CV folds do not carry an external `eval_set`.)*

- **Best Iteration:** `139`

| Model                             |   ETA Val RMSE (min) |   ETA Val R2 |   Test RMSE (min, reporting) |   Test R2 (reporting) |
|:----------------------------------|---------------------:|-------------:|-----------------------------:|----------------------:|
| XGBRegressor (best_iteration=139) |               5.0903 |       0.8741 |                       5.1326 |                 0.877 |

---

## 7. Model Comparison Summary

Target RMSE threshold (`<= 70%` of baseline test RMSE `14.6338 min`): **`<= 10.2436 min`**.

| Model                               | Validation / CV RMSE (min)   |   Test RMSE (min, reporting) | Meets >=30% Reduction Criterion?   |
|:------------------------------------|:-----------------------------|-----------------------------:|:-----------------------------------|
| Baseline (Train Mean)               | N/A                          |                      14.6338 | Baseline                           |
| Linear Regression                   | 4.9685 (5-fold CV)           |                       4.9856 | Yes                                |
| KNN Regressor (k=13)                | 7.0771 (5-fold CV)           |                       7.0054 | Yes                                |
| Ridge                               | 4.9685 (5-fold CV)           |                       4.9858 | Yes                                |
| Lasso                               | 4.9651 (5-fold CV)           |                       4.9861 | Yes                                |
| ElasticNet                          | 4.9668 (5-fold CV)           |                       4.9888 | Yes                                |
| Random Forest (OOB, 300 trees)      | 5.4494 (20% val)             |                       5.4823 | Yes                                |
| XGBoost (early stopping @ iter 139) | 5.0903 (20% val)             |                       5.1326 | Yes                                |
