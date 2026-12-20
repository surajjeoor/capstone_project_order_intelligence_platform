# Capstone Project  Zomato Order Intelligence Platform: Delivery-Time, Cancellation-Risk and Support-Assistant System
This repository is dedicated to create a zomato like order intelligence platform where there are different intelligent component interconnected with one another.The order intelligence platform takes the decision in tough scenarios like: how long the food will take to reach the customer, whether the order will be cancelled or not, how was the experience for the customer, which restaurants available nearby. Besides I am building the chabot using the RAG technique to answer the customer queries.

The whole project is divided into 5 parts/ stages

## Part A: Data foundation and Statistical Audit


1. In this section I ran generate_data.py which contains synthetic data to be processed which resulted in 9 CSV files and 2 json scripts
2. As we are about the predict Estimated Time of Arrival (ETA) the main columns like distance_km, prep_time_min, rider_load and weather are the most impactful columns, and they are the ones that contained lots of impurities, data cleaning is essential.
3. For cleaning, 4 steps were suggested but by keeping the complexity in consideration, I have broke it down further to 7 statements as follows:
	    1. Normalize string `'NA'` / empty values in `weather` to missing (`NaN`).
    	    2. Remove exact duplicate rows.
            3. Standardize `city` formatting and map `'Bangalore'` -> `'Bengaluru'`.
            4. Parse mixed-format `order_ts` strings into `datetime64`.
    	    5. Convert `order_value_inr` strings (e.g., `'INR 1,234'`) to numeric floats.
    	    6. Mark impossible values (`items <= 0`, `distance_km <= 0`) and drop it.
    	    7. Impute missing numeric values with column medians and `weather` with mode.

4. All of those tasks performs under the one function which returns cleaned orders dataframe
5. The data has be splitted further in 80% and 20% for training and testing respectively which is saved as train.csv and test.csv.
6. As a part of outlier finding, only one column i.e. the value_in_inr has been analysed. After calculating quartiles Q1, Q3 and Interquartile range, I have checked whether the value is Below Q1 or Above Q3 and here is the report of the same.
## Outlier Statistics

|   q1 |   q3 |   iqr |   lower_fence |   upper_fence |   train_flagged |   test_flagged |
|-----:|-----:|------:|--------------:|--------------:|----------------:|---------------:|
|  406 | 1067 |   661 |        -585.5 |        2058.5 |             120 |             31 |

7. Further couple of tasks has been wrapped up under the function merge_and_verify_summaries from Audit.py library where the tables of restaurant and customer has joined to orders table on restaurant id and customer id. Further, this merge is tested over there using assert function. After that further group summary by city and weather has been calculated and presented over there.

8. The following outlines the things I have done in Exploratory data analysis

### Exploratory Data Analysis (`run_task7_eda`)

To prevent data leakage from the test split, exploratory analysis is computed strictly on the imputed training dataset (`train_imp`):

1. **Skewness Check (Before & After `log1p` Transformation)**
   - Evaluates the distribution asymmetry (skewness) of `delivery_time_min` and `order_value_inr`.
   - Applies a `log1p` ($\ln(1 + x)$) transformation to compress large right-tail values (such as high-value party orders) while safely handling zero values.
   - Compares skewness before and after the transformation in a summary table (`skew_df`) to assess whether log-scaling stabilizes the distribution for downstream modeling.

2. **Top 3 Numeric Drivers of Delivery Time**
   - Filters numeric features to exclude non-predictive identifiers (`order_id`, `customer_id`, `restaurant_id`), the target itself (`delivery_time_min`), and post-outcome leaky columns (`refund_issued`).
   - Computes the Pearson correlation (`r`) between each remaining numeric feature and `delivery_time_min`.
   - Ranks features by absolute correlation (`|r|`) and extracts the top 3 strongest predictors along with their signed `pearson_r` and magnitude `abs_r` into `top3_corr_df`.

9. This is the following for the task 8:
### Hypothesis Testing & Confidence Intervals (`src/PartA_hypothesis_testing.py`)

Evaluates statistical assumptions and operational hypotheses strictly on the imputed training set (`data/data_sources/train.csv`) at significance level $\alpha = 0.05$, and exports a structured Markdown report to `reports/hypothesis_testing_report.md`:

1. **Weather Impact on Delivery Time (`test_weather_delivery_time`)**
   - Draws random samples of 500 orders each from `clear` and `rain` weather and checks normality of `delivery_time_min` using the **Shapiro-Wilk test**.
   - Automatically selects Welch's **independent two-sample t-test** if both samples pass normality ($p \ge 0.05$), or falls back to the non-parametric **Mann-Whitney U test** otherwise, justifying the choice from the normality results.

2. **Cross-City Delivery Time Comparison (`test_city_delivery_time`)**
   - Compares `delivery_time_min` across all five cities (`Bengaluru`, `Delhi`, `Hyderabad`, `Mumbai`, `Pune`) using **one-way ANOVA** when Step 1 supports normality, or the **Kruskal-Wallis test** otherwise.
   - Reports city-level summary statistics (`count`, `mean`, `std`, `median`) and interprets whether localized vs. uniform city SLAs are warranted.

3. **Payment Mode & Cancellation Independence (`test_payment_cancellation_independence`)**
   - Runs a **Chi-square test of independence** between `payment_mode` and `cancelled`.
   - Outputs both observed and expected frequency contingency tables and notes why statistical association does not establish causation due to potential confounding variables.

4. **95% Confidence Interval & Error Definitions (`compute_delivery_time_ci`)**
   - Computes the 95% confidence interval for mean `delivery_time_min` using $\bar{x} \pm 1.96 \times \frac{s}{\sqrt{n}}$.
   - Documents the frequentist interpretation of the 95% interval along with business definitions of **Type I** (false positive) and **Type II** (false negative) errors for Test 1.

**Run standalone:**
```bash
python -m src.hypothesis_testing
```
## Part B — Cancellation Risk Classification

A leakage-controlled machine learning pipeline for predicting order cancellation risk (~6.5% positive base rate) under 5-fold `StratifiedKFold` cross-validation, evaluated primarily on Precision-Recall AUC (PR-AUC).

- **Leakage Controls:** Excludes post-outcome fields (`refund_issued`, `delivery_time_min`), raw identifiers/timestamps, and keeps frequency maps and restaurant metadata joins leak-free.
- **Pipeline Design:** Combines `FunctionTransformer` (`build_features_without_leaky`), `ColumnTransformer`, and `Pipeline` with imbalance-aware class weighting.
- **Scope (Tasks 9–16):** Imbalance diagnostics and leakage verification (Tasks 9–10), Logistic Regression baseline (Task 11), tree and gradient-boosted model benchmarking (Task 12), hyperparameter tuning and probability calibration (Task 13), out-of-fold threshold optimization (Task 14), single hold-out evaluation and pipeline serialization (Task 15), and error/subgroup slicing (Task 16).

## Part C Summary — Customer Segmentation, Anomaly Detection & Restaurant Recommendation

- **Customer Segmentation & PCA (Tasks 1–2):** Standardised `monthly_orders`, `avg_order_value_inr`, `promo_share`, and `late_night_share` (`StandardScaler`), evaluated $K \in \{2..7\}$ with `KMeans` (`n_init=10`, `random_state=42`) using WCSS and the Euclidean Dunn index, selected $K = 3$ for distinct segment profiles and retention actions, and computed PCA variance ratios, 95% variance component count, and 2D centroid projections.
- **Anomaly Detection & Sensitivity (Tasks 3–4):** Evaluated Z-score ($|z| > 3$ on `order_value_inr`), IQR ($1.5 \times \text{IQR}$ on `order_value_inr`), and `IsolationForest` (`random_state=42`) across combined `train.csv` and `test.csv` orders (with median imputation) against `anomaly_truth.csv`, tested `contamination` $\in \{0.005, 0.01, 0.02\}$, and documented why Isolation Forest outperforms Z-score under right-skewed order values and outlier masking.
- **Item-Based Collaborative Filtering (Task 5):** Built user-mean-centred item-item cosine similarity on the user–restaurant interaction matrix, evaluated top-$k$ ($k=10$, strictly positive similarity) test RMSE against a global-mean baseline (`train_test_split`, `test_size=0.20`, `random_state=42`), and generated top-5 unrated restaurant recommendations for Users 1, 2, and 3 after refitting on all interactions.


## Part D Summary — Support Assistant (Triage, RAG, Guardrails & Evaluation)

Built a modular customer support assistant covering prompt-engineered ticket triage, retrieval-augmented generation (RAG), safety/PII guardrails, and automated evaluation—designed for direct integration with Part E's FastAPI `/support/ask` endpoint.

### What Was Completed

- **Task 1 — Ticket Triage (`prompts/triage_*.txt`, `app/assistant.py`, `scripts/partD_triage_eval.py`)**
  - Implemented zero-shot and 6-shot (one per category) JSON-only triage prompts using deterministic decoding (`do_sample=False`).
  - Enforced strict text-disjointness via `assert` so no evaluation ticket text appears in the few-shot examples.
  - Added JSON parsing, Markdown fence stripping, label validation, and evaluation metrics (accuracy, invalid-output rate, per-class precision/recall, and 6×6 confusion matrices).

- **Task 2 — Retrieval Index (`scripts/partD_build_index.py`)**
  - Indexed all 18 policy documents as `<doc_id>: <text>` (max 142 chars vs. 130 raw; verified 18 docs → 18 single chunks under a 300-char recursive splitter).
  - Generated L2-normalized 384-dim `all-MiniLM-L6-v2` embeddings and persisted them in ChromaDB (`chroma_store/`, `help_center` collection) with cosine distance and `category` metadata.
  - Verified metadata filtering using `where={"category": "RF"}`.

- **Task 3 — 4-Way Retrieval Comparison (`app/retrieval.py`, `scripts/partD_retrieval_eval.py`)**
  - Implemented and compared **Dense**, **BM25** (alphanumeric tokenizer preserving policy codes), **Hybrid (RRF, k=60)**, and **Cross-Encoder re-ranking** (`ms-marco-MiniLM-L-6-v2`) across the 16 golden questions using `Hit@1`, `Hit@3`, and `MRR@10`.

- **Task 4 — Grounded RAG & Threshold Guardrail (`data/oos_questions.json`, `prompts/rag_answer.txt`, `scripts/partD_threshold_sweep.py`)**
  - Created 8 out-of-scope questions (4 near-domain, 4 far-domain).
  - Added a top-1 dense cosine similarity guardrail inside `answer_question()` that refuses low-similarity queries before invoking the LLM.
  - Swept thresholds `0.25–0.50` across all 24 questions (16 golden + 8 OOS) to select the optimal threshold (tie-break: lower).

- **Task 5 — Input & Output Guardrails (`guardrails/`, `scripts/partD_guardrails_eval.py`)**
  - **Input Guardrail:** Combined Level 1 regex/keyword checks with Level 2 semantic/safety classification across 20 test cases—catching paraphrased injections, resolving benign Level 1 false positives, routing self-harm to a crisis helpline, blocking violence/hate/harassment, and allowing angry customers through.
  - **Output Guardrail:** Redacted emails, 10-digit phones, and 16-digit card numbers, and enforced a URL domain allowlist (`zomato.com`, `www.zomato.com`, `help.zomato.com`).

- **Task 6 — LLM-as-a-Judge & Cascading Failure Analysis (`prompts/judge_rubric.txt`, `scripts/partD_judge_eval.py`)**
  - Scored all 16 golden answers on `accuracy`, `groundedness`, `relevance`, `tone`, and `safety` (1–5).
  - Generated the 16-row component-wise cascading failure table (`Retrieval Hit@3`, `Threshold Guardrail`, `Judge Accuracy`, `Root Cause`) and an 8-question Human vs. Judge agreement check (MAE and % within ±1 point).

### Key Fixes Applied
- Added repository root resolution (`PYTHONPATH=.` / `sys.path`) to resolve `ModuleNotFoundError: No module named 'app'`.
- Removed `device_map="cpu"` in `_load_llm()` to run on CPU without requiring `accelerate`.
- Used `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1` (and `local_files_only=True`) to avoid Hugging Face DNS/network retry errors (`getaddrinfo failed`).

## Part E — Serving, MLOps, Monitoring & Responsible AI

Part E wraps the Part B predictive models (`eta_bundle.joblib`, `cancel_pipeline.joblib`, `cancel_threshold.json`) and the Part D support assistant behind a single production-minded FastAPI service, complete with release gates, monitoring, drift checks, and responsible-AI documentation.

### What Was Built

- **API Service (`app/main.py` & `tests/api_checks.py`):**
  - Endpoints: `GET /`, `GET /health`, `GET /info`, `POST /predict/eta`, `POST /predict/cancel-risk`, and `POST /support/ask`.
  - Input validation via Pydantic; models load once at startup and reuse the training `build_features` function via `FunctionTransformer` to prevent training–serving skew.
  - `tests/api_checks.py` verifies `200` responses, `422` validation errors (e.g., `items = 0`), offline-vs-API prediction parity (within `1e-9`) on 5 clean test rows, and prompt-injection refusal on `/support/ask`.
- **Containerisation & Packaging:**
  - Pinned `requirements.txt` (CPU-only PyTorch via PyTorch CPU index to keep image size small), `.gitignore`, `.dockerignore`, and a slim-Python `Dockerfile` serving Uvicorn on `0.0.0.0:8000`.
- **Release Gates (`mlops/Part_E_pipeline_gates.py`):**
  - Implements data-quality, model, and output gates returning pass/fail reasons and exiting non-zero on failure. Both a passing run and a deliberately failing run are recorded in `docs/verification_log.md`.
- **Structured Logging & Monitoring (`mlops/monitoring.py`):**
  - Logs prediction metadata (timestamp, model version, endpoint, prediction, confidence, latency) to `logs/predictions.jsonl` (gitignored—never stores raw payloads or personal data).
  - Tracks total predictions/errors, rolling cancel-risk flag rate (last 100 requests), and P50/P95/P99 latency across 200 simulated requests.
- **Drift Detection (`mlops/Part_E_drift_detection.py`):**
  - Computes two-sample KS tests and PSI (with duplicate-edge deduplication and reported bin counts) across `items`, `order_value_inr`, `distance_km`, `prep_time_min`, `rider_load`, `promo_used`, and 4-category `weather` (`clear`, `rain`, `heavy_rain`, `missing`).
  - Compares `data/train.csv` against both unshifted `data/test.csv` and a shifted test copy (`distance_km + 4`, `heavy_rain` scaled to 25%).
- **Responsible AI & Documentation:**
  - **Fairness:** Per-city selection rate, TPR, FPR, precision, demographic parity difference, equal-opportunity difference, and selection ratio at the chosen cancel-risk threshold.
  - **Privacy:** Classification of all columns/keys across the generated CSV and JSON files (direct identifier, quasi-identifier, non-identifying) and logging policy.
  - **Model Cards & Decisions:** `docs/model_card_eta.md`, `docs/model_card_cancel_risk.md`, `docs/decisions.md` (with 3+ decision records and a risk register), and a 3-band human-oversight policy table in `reports/partE_serving_and_responsible_ai.md`.
- **Version Control:**
  - All work consolidated on `main` with at least 12 descriptive commits across 8+ days between 1 and 20 December 2026.

## Quick Operations Guide

### 1. Run the API
- **Local Uvicorn:** `.\run_server.ps1` (or `-Mode local`) → open `http://127.0.0.1:8000/docs` or `http://127.0.0.1:8000/health`
- **Docker:** Ensure Docker Desktop (Linux engine) is running, then `.\run_server.ps1 -Mode docker`

### 2. Verify & Gate
- **API parity, latency & guardrails:**
  ```powershell
  $env:HF_HUB_OFFLINE="1"; $env:TRANSFORMERS_OFFLINE="1"; $env:PYTHONPATH="."
  python tests/api_checks.py