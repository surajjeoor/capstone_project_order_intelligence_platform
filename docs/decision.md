# Architecture Decision Records (ADRs) & Risk Register

## ADR-001: Embed `build_features` Inside Saved Pipelines via `FunctionTransformer`
- **Context:** Offline training scripts and the online FastAPI service must execute identical feature engineering (including training-set `restaurant_id` frequency encoding) without training-serving skew.
- **Decision:** Wrap `build_features(df, freq_counts)` as the first step of both `eta_pipeline.joblib` and `cancel_pipeline.joblib` using `FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})`.
- **Consequence:** Zero duplicate feature-engineering code in `app/main.py` and exact parity (`<= 1e-9`) between API and offline predictions. Model artifacts must only be loaded from trusted sources because they use `joblib`/pickle.

## ADR-002: Select Cancellation Threshold by Business Cost Instead of 0.50
- **Context:** The positive class (`cancelled == 1`) is rare (~6.5%), and mistakes have asymmetric costs: a missed cancellation (FN) wastes a rider dispatch (INR 120), while a false alarm (FP) triggers a confirmation call (INR 15).
- **Decision:** Sweep thresholds `0.05–0.95` on training out-of-fold probabilities only, save the minimum-cost threshold in `models/cancel_threshold.json`, and apply that fixed threshold at serving time.
- **Consequence:** Higher recall and significantly lower business cost per 1,000 orders than the default `0.50` threshold, at the trade-off of more proactive confirmation calls.

## ADR-003: Refuse Out-of-Scope Support Queries Before Invoking the LLM
- **Context:** Small local instruction-tuned LLMs can hallucinate policy details when asked questions unsupported by the 18-document `help_center.json` corpus.
- **Decision:** Enforce a top-1 dense cosine similarity threshold check (`1 - distance`) from ChromaDB *before* calling the LLM, returning `"I don't have information about that. Please contact support."` whenever similarity falls below the optimal threshold chosen via sweep (`0.25–0.50`).
- **Consequence:** Eliminates unnecessary LLM compute and prevents hallucinated answers on out-of-scope queries, with a minor trade-off of refusing borderline phrasing if the threshold is set too high.

## ADR-004: Store No Raw Request Bodies or Personal Data in Prediction Logs
- **Context:** Monitoring requires latency, prediction, and error telemetry in `logs/predictions.jsonl`, but logging raw payloads risks leaking personal or sensitive data.
- **Decision:** Log only `timestamp`, `model_version`, `endpoint`, `prediction`, `confidence`, and `latency_ms`—never raw request bodies, emails, phone numbers, or API keys.
- **Consequence:** Strong privacy posture and compact logs suitable for operational monitoring; debugging individual bad requests relies on aggregate metrics rather than replaying customer PII.

---

## Risk Register

| ID | Risk | Likelihood | Impact | Mitigation |
| :--- | :--- | :---: | :---: | :--- |
| R-01 | Training-serving skew between scripts and API | Low | High | Embedded `FunctionTransformer` + automated parity test (`<= 1e-9`) in `tests/api_checks.py`. |
| R-02 | Distribution drift (e.g., monsoon `heavy_rain` or longer delivery distances) | Medium | High | Weekly KS + PSI monitoring in `mlops/drift.py`; retrain when `PSI > 0.2`. |
| R-03 | Prompt injection or PII leakage in `/support/ask` | Medium | High | Two-level input guardrail (`guardrails/input_guard.py`) + regex PII/URL output filter (`guardrails/output_guard.py`). |
| R-04 | Uneven cancellation flagging across cities | Medium | Medium | Regular per-city fairness audit (selection ratio, TPR, FPR) and human review for medium/high bands. |
| R-05 | Missing `chroma_store/` inside slim Docker container | High | Low | Documented in `docs/verification_log.md`; `/support/ask` fails safely with `refused: true`. |