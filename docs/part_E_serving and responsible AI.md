# Part E — Serving, MLOps, Monitoring, and Responsible AI

## 1. Serving & Verification Summary
- FastAPI service (`app/main.py`) exposes `GET /`, `GET /health`, `GET /info`, `POST /predict/eta`, `POST /predict/cancel-risk`, and `POST /support/ask`.
- Both models (`models/eta_bundle.joblib`, `models/cancel_pipeline.joblib`) and `models/cancel_threshold.json` are loaded once at startup via FastAPI `lifespan`.
- Verbatim outputs for `tests/api_checks.py` (including 5-row `1e-9` parity, `422` validation, injection refusal), Docker build/run, release gate pass/fail runs, 200-request latency quantiles (`P50`, `P95`, `P99`), and 20 sample `logs/predictions.jsonl` lines are recorded in `docs/verification_log.md`.
- **Why P99 matters more than average latency:** The mean hides rare slow outliers, whereas P99 captures the worst-case experience of 1 in 100 requests where timeouts, retries, and user frustration concentrate.
- **Why the 5% minority-share gate is configurable:** For naturally rare events (such as fraud or cancellations below 5%), a rigid 5% floor would block valid data; making it configurable lets teams relax it intentionally without disabling other data-quality checks.

---

## 2. Drift Detection (`mlops/drift.py`)

### Table A: Reference (`data/train.csv`) vs. Unshifted Test (`data/test.csv`)
=== Drift Report A: Reference (train.csv) vs. Unshifted Test (test.csv) ===
| Feature | Type | Bins Used | KS Statistic | KS p-value | PSI | Flag |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `items` | numeric | 6 | 0.0177 | 0.6041 | 0.0036 | no drift |
| `order_value_inr` | numeric | 10 | 0.0210 | 0.3845 | 0.0051 | no drift |
| `distance_km` | numeric | 10 | 0.0230 | 0.2807 | 0.0015 | no drift |
| `prep_time_min` | numeric | 10 | 0.0137 | 0.8774 | 0.0095 | no drift |
| `rider_load` | numeric | 5 | 0.0027 | 1 | 0.0001 | no drift |
| `promo_used` | numeric | 1 | 0.0050 | 1 | 0.0000 | no drift |
| `weather` | categorical | 4 | — | — | 0.0008 | no drift |

### Table B: Reference (`data/train.csv`) vs. Shifted Test (`distance_km + 4`, `heavy_rain = 25%`)
=== Drift Report B: Reference (train.csv) vs. Shifted Test ===
| Feature | Type | Bins Used | KS Statistic | KS p-value | PSI | Flag |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `items` | numeric | 6 | 0.0177 | 0.6041 | 0.0036 | no drift |
| `order_value_inr` | numeric | 10 | 0.0210 | 0.3845 | 0.0051 | no drift |
| `distance_km` | numeric | 10 | 0.6214 | 3.355e-321 | 4.8835 | significant drift |
| `prep_time_min` | numeric | 10 | 0.0137 | 0.8774 | 0.0095 | no drift |
| `rider_load` | numeric | 5 | 0.0027 | 1 | 0.0001 | no drift |
| `promo_used` | numeric | 1 | 0.0050 | 1 | 0.0000 | no drift |
| `weather` | categorical | 4 | — | — | 0.2365 | significant drift |

*(Note: Any column excluded by the Part B leakage register is still monitored as an input and marked `"not a model feature"`.)*

**Retraining Rule:** If any core model feature exhibits significant drift (`PSI > 0.2`) for two consecutive monitoring windows (or if `weather` shifts by more than 10 percentage points alongside a measurable drop in live PR-AUC or ETA RMSE), trigger an automated retraining pipeline on the latest clean data window. Monitor-band features (`0.1 <= PSI <= 0.2`) are reviewed weekly before deciding whether to retrain.

---

## 3. Responsible AI — Fairness Analysis

Evaluated on `data/test.csv` at the saved cancel-risk threshold `0.50`:

| City | Orders | Positives | Selection Rate | TPR | FPR | Precision |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Bengaluru | 468 | 31 | 0.00 | 0.06 | 0.00 | 1.00 |
| Mumbai | 501 | 38 | 0.01 | 0.05 | 0.00 | 0.50 |
| Delhi | 453 | 24 | 0.00 | 0.00 | 0.00 | 0.00 |
| Hyderabad | 421 | 25 | 0.00 | 0.00 | 0.01 | 0.00 |
| Pune | 454 | 34 | 0.00 | 0.00 | 0.00 | 0.00 |

- **Demographic Parity Difference** (`max(selection_rate) - min(selection_rate)`): `0.0058`
- **Equal-Opportunity Difference** (`max(TPR) - min(TPR)`): `0.0645`
- **Selection Ratio** (`min(selection_rate) / max(selection_rate)`): `0.2759` (`FLAG < 0.80`)

**Interpretation & Mitigation:** Because each city has a relatively small number of positive cancellations in the test split, per-city TPR and FPR can fluctuate due to sampling noise alone. If a genuine disparity persists across larger windows, one practical mitigation is city-specific threshold calibration to equalise TPR across cities; the trade-off is a modest increase in false-positive confirmation calls (INR 15 each) in lower-risk cities and slightly higher overall operational cost.

---

## 4. Responsible AI — Privacy Classification Table

- **Pseudonymisation:** Replacing a direct identifier (like `order_id` or `customer_id`) with a reversible or keyed token so records can still be linked internally without exposing the original identifier.
- **Anonymisation:** Permanently stripping or aggregating identifying information so a record can no longer be linked back to an individual, even with auxiliary data.

**Logging Decision:** Prediction logs (`logs/predictions.jsonl`) store **no identifiers at all** (only `timestamp`, `model_version`, `endpoint`, `prediction`, `confidence`, and `latency_ms`), because operational monitoring only requires aggregate rates and latency distributions—eliminating re-identification risk while keeping log hygiene simple.

| File | Column / Key | Classification | Rationale |
| :--- | :--- | :--- | :--- |
| `orders.csv` | `order_id` | direct identifier | Uniquely identifies a single order. |
| `orders.csv` | `customer_id` | direct identifier | Links directly to a customer profile. |
| `orders.csv` | `restaurant_id` | quasi-identifier | Narrowly scopes location/merchant when combined with time/city. |
| `orders.csv` | `order_ts` | quasi-identifier | Timestamp can re-identify orders when combined with city/value. |
| `orders.csv` | `city` | quasi-identifier | Coarse location attribute. |
| `orders.csv` | `items` | non-identifying | Count of items in basket. |
| `orders.csv` | `order_value_inr` | quasi-identifier | Specific basket amount could help correlate with an order receipt. |
| `orders.csv` | `distance_km` | quasi-identifier | Distance narrows down delivery pair when combined with restaurant/time. |
| `orders.csv` | `prep_time_min` | non-identifying | Operational kitchen duration. |
| `orders.csv` | `rider_load` | non-identifying | Aggregate rider concurrency count. |
| `orders.csv` | `weather` | non-identifying | Public environmental condition. |
| `orders.csv` | `payment_mode` | non-identifying | General payment channel (`upi`, `card`, `cod`, `wallet`). |
| `orders.csv` | `promo_used` | non-identifying | Binary promotion indicator. |
| `orders.csv` | `delivery_time_min` | non-identifying | Target ETA duration. |
| `orders.csv` | `cancelled` | non-identifying | Binary outcome label. |
| `orders.csv` | `refund_issued` | non-identifying | Binary post-outcome refund flag. |
| `restaurants.csv` | `restaurant_id` | direct identifier | Unique restaurant key. |
| `restaurants.csv` | `cuisine` | non-identifying | Broad cuisine category. |
| `restaurants.csv` | `rating` | non-identifying | Aggregate restaurant rating. |
| `restaurants.csv` | `avg_prep_min` | non-identifying | Average preparation time. |
| `restaurants.csv` | `price_tier` | non-identifying | Coarse price band (1–3). |
| `customers.csv` | `customer_id` | direct identifier | Uniquely identifies a customer. |
| `customers.csv` | `city` | quasi-identifier | Coarse location attribute. |
| `customers.csv` | `monthly_orders` | quasi-identifier | Behavioural summary; could narrow identity in small groups. |
| `customers.csv` | `avg_order_value_inr` | quasi-identifier | Behavioural spend profile. |
| `customers.csv` | `promo_share` | non-identifying | General promotion usage ratio. |
| `customers.csv` | `late_night_share` | non-identifying | General ordering-time ratio. |
| `interactions.csv` | `user_id` | direct identifier | Unique panel user identifier. |
| `interactions.csv` | `restaurant_id` | quasi-identifier | Merchant reference in rating pair. |
| `interactions.csv` | `rating` | non-identifying | Integer score (1–5). |
| `tickets.csv` | `ticket_id` | direct identifier | Uniquely identifies a support ticket. |
| `tickets.csv` | `text` | quasi-identifier | Free text may contain personal or order-specific details. |
| `tickets.csv` | `category` | non-identifying | One of 6 coarse issue labels. |
| `anomaly_truth.csv` | `order_id` | direct identifier | Links directly to an order. |
| `help_center.json` | `doc_id` | non-identifying | Public policy document identifier. |
| `help_center.json` | `text` | non-identifying | Public policy rule text. |
| `golden_set.json` | `question` | non-identifying | Synthetic benchmark evaluation question. |
| `golden_set.json` | `expected_doc_id` | non-identifying | Ground-truth policy document identifier. |

---
## Resolving GitHub `GH001` Large File Error for Model Artifacts

### Context
Pushing trained ML artifacts for `capstone_project_order_intelligence_platform` to GitHub failed because `trees.joblib` (189.17 MB) exceeded GitHub's 100 MB file size limit (and the project's 25 MB/file guideline). Additional oversized ETA artifacts were also present locally.

### Actions Taken
1. **Updated `.gitignore` for `models/`:** Allowed required model files (`eta_pipeline.joblib`, `cancel_pipeline.joblib`, `cancel_threshold.json`, `cancel_mlp.pt`) while keeping ignored outputs (`logs/predictions.jsonl`, `chroma_store/`).
2. **Audited file sizes in PowerShell:** Confirmed `cancel_*` artifacts were small (`<= 1.08 MB`), while `eta_pipeline.joblib` (`39.6 MB`) and `eta_bundle.joblib` (`39.56 MB`) exceeded 25 MB.
3. **Compressed saved models:** Loaded existing `.joblib` artifacts and re-saved them with `joblib.dump(..., compress=3)` (resolving the `NameError: name 'model' is not defined` issue).
4. **Stripped `trees.joblib` from Git history:** Rewrote commit history to permanently remove the 189.17 MB blob (which automatically dropped the `origin` remote when using `git-filter-repo`).
5. **Restored remote & pushed:** Re-added `origin`, fetched the remote state to resolve the `stale info` rejection on `--force-with-lease`, and prepared the final force push to `main`.

### Key Commands Used

```powershell
# 1. Inspect model file sizes (MB)
Get-ChildItem -Path models | Select-Object Name, @{Name="SizeMB";Expression={[math]::Round($_.Length / 1MB, 2)}}

# 2. Compress an existing saved model in place
python -c "import joblib; m = joblib.load('models/eta_pipeline.joblib'); joblib.dump(m, 'models/eta_pipeline.joblib', compress=3)"

# 3. Check which commits contain trees.joblib
git log --all --stat -- "*trees.joblib"

# 4. Remove trees.joblib from Git history
git filter-branch --force --index-filter "git rm --cached --ignore-unmatch trees.joblib */trees.joblib" --prune-empty --tag-name-filter cat -- --all
# Or using git-filter-repo:
# git filter-repo --path trees.joblib --invert-paths --force

# 5. Re-add origin remote (if removed by git-filter-repo)
git remote add origin [https://github.com/surajjeoor/capstone_project_order_intelligence_platform.git](https://github.com/surajjeoor/capstone_project_order_intelligence_platform.git)

# 6. Stage, commit, sync, and force push cleaned main branch
git add .gitignore models/
git commit -m "Add compressed model artifacts under 25 MB"
git fetch origin
git push -u origin main --force-with-lease

```


