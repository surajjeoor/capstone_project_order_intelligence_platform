# Model Card — Delivery-Time (ETA) Regression Model

## Model Details
- **Model Name / Version:** `eta_pipeline` (`eta-v1.0.0`)
- **Artifact Path:** `models/eta_pipeline.joblib`
- **Model Type:** [e.g., Ridge / Random Forest / XGBoost Regressor] inside a scikit-learn `Pipeline`
- **First Pipeline Step:** `FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})`

## Intended Use
- **Primary Use:** Predict expected food delivery time (`delivery_time_min`) at order placement so customers see an accurate, trustworthy ETA.
- **Intended Users:** Order Intelligence Platform API (`POST /predict/eta`), customer-facing checkout/tracking screens.
- **Out-of-Scope Use:** Not intended for penalising delivery riders directly, legal SLA enforcement without human review, or extrapolating outside the 5 supported cities (`Bengaluru`, `Mumbai`, `Delhi`, `Hyderabad`, `Pune`).

## Training Data
- **Dataset:** `data/train.csv` (80% stratified split of 11,960 cleaned orders, seed `42`).
- **Features:** Order and restaurant attributes available at prediction time (`restaurant_id`, `order_ts`, `city`, `items`, `order_value_inr`, `distance_km`, `prep_time_min`, `rider_load`, `weather`, `payment_mode`, `promo_used`), engineered via `src/features.py` (cyclical hour, peak-hour flag, restaurant training frequency encoding, interactions).
- **Exclusions:** `order_id`, `customer_id`, `cancelled`, `refund_issued`, and `delivery_time_min` (target).

## Metrics
- **Overall Test Performance (from `FINAL` row of `experiments/experiment_log.csv`):**
  - Baseline RMSE (training mean): `53.9671` min
  - Test RMSE: `4.9856` min (`90.77%` reduction vs. baseline; target: `>= 30%`)
  - Test MAE: `3.6587` min
  - Test R²: `0.9966`

## Limitations
- Prediction error spread grows for long-distance orders and missing `distance_km` orders.
- Trained on synthetic data (Jan–Apr 2026) for 5 Indian cities; does not capture real-world traffic incidents, festivals, or strikes.
- Requires retraining if feature drift (`PSI > 0.2`) occurs in `distance_km` or `weather`.

## Ethical Considerations
- Over-promising ETAs harms customer trust; under-promising hurts conversion.
- Regional differences in weather or distance distributions can yield uneven error rates across cities; segment RMSE should be monitored regularly so no city consistently receives worse estimates.