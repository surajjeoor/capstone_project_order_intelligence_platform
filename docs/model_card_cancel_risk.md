# Model Card — Cancellation-Risk Classifier

## Model Details
- **Model Name / Version:** `cancel_pipeline` (`cancel-v1.0.0`)
- **Artifact Paths:** `models/cancel_pipeline.joblib`, `models/cancel_threshold.json`
- **Model Type:** [e.g., XGBoost / Logistic Regression / Random Forest] inside a scikit-learn / `imblearn` `Pipeline`
- **Operating Threshold:** `0.0800` (selected on training out-of-fold predictions by minimising business cost: FN = INR 120, FP = INR 15)

## Intended Use
- **Primary Use:** Predict probability of order cancellation (`cancelled == 1`) at order time so operations can proactively confirm high-risk orders before wasting a rider dispatch.
- **Intended Users:** Order Intelligence Platform API (`POST /predict/cancel-risk`) and operations support teams.
- **Out-of-Scope Use:** Not intended to automatically reject/cancel customer orders without human oversight, nor to discriminate against customers or restaurants.

## Training Data
- **Dataset:** `data/train.csv` (80% stratified split on `cancelled`, seed `42`; positive class rate ≈ 6.53%).
- **Leakage Controls:** Post-outcome columns `refund_issued` and `delivery_time_min` are strictly excluded from the feature set.
- **Preprocessing:** `FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})` embedded directly inside the saved pipeline.

## Metrics
- **Overall Test Performance (at saved threshold `0.0800`):**
  - PR-AUC: `0.2343 ± 0.0220` (no-skill baseline = positive rate ≈ `0.0653`)
  - Precision: `0.1572` | Recall: `0.6337` | F1: `0.2480`
  - Expected Cost: INR `11647.97` per 1,000 orders (vs. INR `16076` at default 0.50 threshold)
- **City Fairness Summary (Test Set):**
  - Selection Ratio (`min/max`): `0.2083`
  - Demographic Parity Difference: `0.0988`
  - Equal-Opportunity Difference: `0.3077`

## Limitations
- Small positive class count (~6.5% overall, fewer per city) causes higher variance in per-city TPR/FPR estimates.
- Probability calibration may degrade under weather or distance distribution shifts.
- A neural-network challenger (`models/cancel_mlp.pt`) was evaluated in Part B Stage 3 for comparison.

## Ethical Considerations
- False positives trigger a proactive confirmation call (minor friction, INR 15 cost); excessive flagging in one city or payment mode could degrade user experience unfairly.
- Automated actions are bounded by the 3-band human oversight policy so no customer order is auto-cancelled by the model.