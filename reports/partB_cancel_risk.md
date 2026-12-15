# Part B — Stage 2: Order Cancellation Risk Report

## Task 9 — Framing & Imbalance Diagnostics

- **Train counts:** `0` = 8578 (93.40%), `1` = 606 (6.60%)
- **Test counts:** `0` = 2145 (93.38%), `1` = 152 (6.62%)
- **Dummy 'never cancelled' Accuracy:** 0.9338 (93.38%)
- **No-skill Precision-Recall AUC:** 0.0662

**Why Accuracy & ROC-AUC mislead:** A dummy model predicting all orders as non-cancelled achieves 93.38% accuracy while catching 0 cancellations, and ROC-AUC gets inflated by the huge number of easy true negatives.

**Why PR-AUC is preferred:** Precision-Recall AUC focuses directly on the rare positive class (`cancelled = 1`), measuring the trade-off between catching true cancellations (recall) and avoiding false alarms (precision) without dilution from majority negatives.

## Task 10 — Leakage Check & Leak-Free Feature Setup

- **Leaky Model Test ROC-AUC:** 0.9988
- **Leaky Model Test PR-AUC:** 0.9815

- **Why `refund_issued` leaks:** Refunds are only issued after an order is cancelled or fails delivery—it is an effect of cancellation, not an input available at checkout.
- **Why `delivery_time_min` leaks:** Cancelled orders never complete delivery, so `delivery_time_min` is systematically `NaN` whenever `cancelled == 1`.

## Task 11 — Logistic Regression Baseline (5-Fold Stratified CV)

- **PR-AUC:** 0.2343 ± 0.0220
- **ROC-AUC:** 0.7660 ± 0.0246
- **F1 (at 0.5 threshold):** 0.2457 ± 0.0128



## Task 12 — Tree-Based & Gradient-Boosted Comparison

| Model                    | PR-AUC          | ROC-AUC         | F1 (0.5)        |
|:-------------------------|:----------------|:----------------|:----------------|
| Random Forest (balanced) | 0.2163 ± 0.0245 | 0.7544 ± 0.0215 | 0.2834 ± 0.0143 |
| XGBoost                  | 0.2094 ± 0.0134 | 0.7369 ± 0.0236 | 0.2407 ± 0.0134 |
| LightGBM                 | 0.1865 ± 0.0137 | 0.7165 ± 0.0173 | 0.2501 ± 0.0159 |
| Decision Tree (balanced) | 0.1538 ± 0.0177 | 0.6932 ± 0.0424 | 0.2191 ± 0.0178 |

**Why regularized shallow trees win:**
Unconstrained trees (`max_depth=None`) memorize rare positive rows and collapse on out-of-fold PR-AUC. Keeping shallow depth (`max_depth=4–6`) and `min_samples_leaf` prevents overfitting while capturing non-linear interactions (e.g., bad weather + long distance + peak dinner hour).

**Winner model:** Random Forest (balanced)


## Task 14 — Threshold Optimization & Cost Analysis (OOF)

Cost weights: `FN = INR 250`, `FP = INR 25` (swept `0.05` to `0.95` on training out-of-fold probabilities only).

| Strategy             |   threshold |   precision |   recall |     f1 |   flag_rate |   cost_per_order_inr |   cost_per_1000_orders_inr |
|:---------------------|------------:|------------:|---------:|-------:|------------:|---------------------:|---------------------------:|
| Default (0.50)       |       0.5   |      0.5152 |   0.0281 | 0.0532 |      0.0036 |                16.08 |                    16076.9 |
| Max F1 Score         |       0.145 |      0.2424 |   0.368  | 0.2923 |      0.1002 |                12.32 |                    12323.1 |
| Min Expected Cost    |       0.08  |      0.1572 |   0.6337 | 0.2519 |      0.266  |                11.65 |                    11648   |
| High Recall (>= 60%) |       0.085 |      0.16   |   0.604  | 0.253  |      0.249  |                11.76 |                    11762.3 |

**Chosen Threshold for Task 15:**
- **Optimal Threshold (Min Cost):** `0.0800`
- **Precision:** `0.1572`
- **Recall:** `0.6337`
- **Flag Rate:** `0.2660` (26.6% of orders)
- **Expected OOF Cost:** `INR 11.65` per order (`INR 11647.97` per 1,000 orders)


## Task 14 — Threshold Optimization & Cost Analysis (OOF)

Cost weights: `FN = INR 250`, `FP = INR 25` (swept `0.05` to `0.95` on training out-of-fold probabilities only).

| Strategy             |   threshold |   precision |   recall |     f1 |   flag_rate |   cost_per_order_inr |   cost_per_1000_orders_inr |
|:---------------------|------------:|------------:|---------:|-------:|------------:|---------------------:|---------------------------:|
| Default (0.50)       |       0.5   |      0.5152 |   0.0281 | 0.0532 |      0.0036 |                16.08 |                    16076.9 |
| Max F1 Score         |       0.145 |      0.2424 |   0.368  | 0.2923 |      0.1002 |                12.32 |                    12323.1 |
| Min Expected Cost    |       0.08  |      0.1572 |   0.6337 | 0.2519 |      0.266  |                11.65 |                    11648   |
| High Recall (>= 60%) |       0.085 |      0.16   |   0.604  | 0.253  |      0.249  |                11.76 |                    11762.3 |

**Chosen Threshold for Task 15:**
- **Optimal Threshold (Min Cost):** `0.0800`
- **Precision:** `0.1572`
- **Recall:** `0.6337`
- **Flag Rate:** `0.2660` (26.6% of orders)
- **Expected OOF Cost:** `INR 11.65` per order (`INR 11647.97` per 1,000 orders)

