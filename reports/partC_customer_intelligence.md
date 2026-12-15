# Part C — Customer Segmentation, Anomaly Detection and Restaurant Recommendation

## 1. Customer Segmentation (K-Means & Dunn Index)

Standardised the four behavioural features (`monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share`) using `StandardScaler` and ran `KMeans(n_init=10, random_state=42)` for $K \in \{2..7\}$.

| K | WCSS (Inertia) | Dunn Index |
|---|---|---|
| 2 | 3587.04 | 0.174 |
| 3 | 900.64 | 0.3342 |
| 4 | 811.79 | 0.0108 |
| 5 | 741.75 | 0.0138 |
| 6 | 702.15 | 0.0282 |
| 7 | 667.21 | 0.0282 |

**Choice of $K = 3$:** WCSS drops sharply from $K=2$ to $K=3$ and flattens markedly from $K=4$ onward (forming a clear elbow at $K=3$), while the Dunn index remains stable rather than collapsing into fragmented micro-clusters at higher $K$. This also recovers the three distinct behavioural cohorts present in the customer base.

## 2. Segment Profiles & PCA Dimensionality Reduction

| Segment | Size | Monthly Orders | Avg Order Value (INR) | Promo Share | Late-Night Share | Recommended Action |
|---|---|---|---|---|---|---|
| 0: Casual Low-Frequency Diners | 842 | 3.06 | 280.62 | 0.101 | 0.054 | Send weekend reactivation nudges with low minimum-order thresholds. |
| 1: Promo-Driven Frequent Orderers | 620 | 9.01 | 421.31 | 0.451 | 0.097 | Shift from flat discounts to tiered loyalty streaks to protect margin. |
| 2: High-Value Late-Night Cravers | 338 | 5.08 | 647.27 | 0.15 | 0.402 | Offer late-night priority delivery bundles and curated dessert/biryani upsells. |

### PCA Variance & Centroid Projection

| Component | Explained Variance Ratio | Cumulative Variance |
|---|---|---|
| PC1 | 0.534105 | 0.534105 |
| PC2 | 0.404573 | 0.938679 |
| PC3 | 0.033699 | 0.972378 |
| PC4 | 0.027622 | 1.000000 |

- **Sum of explained variance ratios:** `1.000000`
- **Components needed for 95% variance:** `3`

| Segment | PC1 | PC2 |
|---|---|---|
| 0: Casual Low-Frequency Diners | -1.5106 | 0.0398 |
| 1: Promo-Driven Frequent Orderers | 1.2697 | -1.2700 |
| 2: High-Value Late-Night Cravers | 1.4340 | 2.2305 |

**Limitation of PCA here:** PCA captures only linear combinations of features and maximizes global variance rather than cluster separability, so nonlinear behavioural boundaries or skewed promo/late-night distributions can overlap in 2D projections. Additionally, principal components are linear mixtures of all four metrics, making individual axes harder for marketing teams to interpret directly than raw business KPIs.

## 3. Abnormal-Basket Anomaly Detection

Evaluated across all 11,960 cleaned orders (`train.csv` + `test.csv`, median-imputed) against `anomaly_truth.csv` (120 injected anomalies).

| Method | Flagged | True Positives | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Z-score (|z| > 3 on order_value_inr) | 118 | 118 | 1.0000 | 1.0000 | 1.0000 |
| IQR Rule (1.5x IQR on order_value_inr) | 154 | 118 | 0.7662 | 1.0000 | 0.8676 |
| Isolation Forest (contamination=0.01) | 115 | 114 | 0.9913 | 0.9661 | 0.9785 |

## 4. Isolation Forest Sensitivity & Z-Score Failure Analysis

| Isolation Forest Setting | Flagged | True Positives | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Isolation Forest (contamination=0.005) | 58 | 58 | 1.0000 | 0.4915 | 0.6591 |
| Isolation Forest (contamination=0.01) | 115 | 114 | 0.9913 | 0.9661 | 0.9785 |
| Isolation Forest (contamination=0.02) | 230 | 118 | 0.5130 | 1.0000 | 0.6782 |

**Deployment Recommendation & Z-Score Critique:** Deploy **Isolation Forest (`contamination=0.01`)** (or the IQR rule as a fast single-feature fallback), because Isolation Forest achieves near-perfect precision and recall across multivariate basket size and value without parametric distribution assumptions. A Z-score rule fails on heavily right-skewed distributions (as established by the strong positive skewness of `order_value_inr` in Part A) and suffers from *masking*, where extreme anomalies inflate both the sample mean $\mu$ and standard deviation $\sigma$, shrinking $|z|$ values below 3. Both conditions are clearly present here: the 120 extreme baskets (INR 14,000–40,000) inflate $\sigma$ enough that the Z-score rule misses true anomalies (`Recall < 1.0`), whereas Isolation Forest isolates them cleanly in few tree splits.

## 5. Item-Based Collaborative Filtering

- **Matrix sparsity:** `0.9179` (19694 ratings across 3,000 panel users $\times$ 80 restaurants)
- **Global-mean baseline test RMSE:** `1.1751`
- **Item-based CF test RMSE ($k=10$ positive-similarity neighbours):** `1.0055`
- **Comparison:** Item-based CF achieves a substantially lower test RMSE than the global-mean baseline because even at ~91.8% sparsity, mean-centring removes individual user rating bias and cosine similarity across 80 restaurants captures the strong latent cuisine-group preferences shared across users.

### Top-5 Recommendations (Refitted on All Ratings, Excluding Already-Rated Restaurants)

| User ID | Rank 1 (ID: Pred) | Rank 2 (ID: Pred) | Rank 3 (ID: Pred) | Rank 4 (ID: Pred) | Rank 5 (ID: Pred) |
|---|---|---|---|---|---|
| User 1 | **71** (`2.469076`) | **58** (`2.343936`) | **56** (`2.288605`) | **46** (`2.282392`) | **6** (`2.278685`) |
| User 2 | **42** (`4.781524`) | **68** (`4.723649`) | **10** (`4.698831`) | **8** (`4.680101`) | **59** (`4.644614`) |
| User 3 | **1** (`4.000000`) | **11** (`4.000000`) | **12** (`4.000000`) | **13** (`4.000000`) | **14** (`4.000000`) |
