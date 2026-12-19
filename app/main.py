from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import time
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
import joblib
import pandas as pd
from pydantic import BaseModel, Field

from app.assistant import REFUSAL_MESSAGE, answer_question
from guardrails.input_guard import check_input_guardrail
from guardrails.output_guard import sanitize_output
from mlops.monitoring import monitor

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ETA_MODEL_PATH = PROJECT_ROOT/"models"/"eta_bundle.joblib"
CANCEL_MODEL_PATH = PROJECT_ROOT/"models"/"cancel_pipeline.joblib"
CANCEL_THRESHOLD_PATH = PROJECT_ROOT/"models"/"cancel_threshold.json"

ETA_MODEL_VERSION = os.getenv("ETA_MODEL_VERSION", "eta-v1.0.0")
CANCEL_MODEL_VERSION = os.getenv("CANCEL_MODEL_VERSION", "cancel-v1.0.0")
SUPPORT_MODEL_VERSION = os.getenv("SUPPORT_MODEL_VERSION", "support-v1.0.0")
SUPPORT_SIM_THRESHOLD = float(os.getenv("SUPPORT_SIM_THRESHOLD", "0.35"))

def _unwrap_estimator(
    obj,
    preferred_eta_keys=(
        "xgboost",
        "random_forest",
        "ridge",
        "elastic_net",
        "lasso",
        "linear_regression",
        "knn",
    ),
):
    if hasattr(obj, "predict"):
        return obj
    if isinstance(obj, dict) and isinstance(obj.get("models"), dict):
        models = obj["models"]
        for key in preferred_eta_keys:
            est = models.get(key)
            if est is not None and hasattr(est, "predict"):
                return est
        for est in models.values():
            if hasattr(est, "predict"):
                return est
    raise TypeError(f"Could not find a fitted estimator in {type(obj).__name__}")

def _assert_classifier(model, name: str):
    if not hasattr(model, "predict_proba"):
        raise TypeError(f"{name} ({type(model).__name__}) does not support predict_proba().")
    return model

# Shared state loaded once at startup
STATE: dict[str, Any] = {
    "eta_pipeline": None,
    "cancel_pipeline": None,
    "cancel_threshold": 0.5,
}


def _extract_threshold(path: Path) -> float:
    data = json.loads(path.read_text(encoding="utf-8"))
    for key in ("threshold", "best_threshold", "optimal_threshold"):
        if key in data:
            return float(data[key])
    raise KeyError(f"No threshold key found in {path}: {list(data.keys())}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    eta_obj = joblib.load(ETA_MODEL_PATH)
    cancel_obj = joblib.load(CANCEL_MODEL_PATH)

    STATE["eta_pipeline"] = _unwrap_estimator(eta_obj)
    STATE["cancel_pipeline"] = _assert_classifier(cancel_obj,"cancel_offline")
    STATE["cancel_threshold"] = _extract_threshold(CANCEL_THRESHOLD_PATH)

    # Optional: keep bundle metadata if you want to surface it in /info
    if isinstance(eta_obj, dict):
        STATE["eta_bundle_meta"] = {
            "schema_version": eta_obj.get("schema_version"),
            "sklearn_version": eta_obj.get("sklearn_version"),
            "available_models": list(eta_obj.get("models", {}).keys()),
        }

    yield
    STATE.clear()


app = FastAPI(
    title="Zomato Order Intelligence Platform API",
    version="1.0.0",
    lifespan=lifespan,
)


# -------------------- Pydantic Request Models --------------------
class OrderFeaturesRequest(BaseModel):
    restaurant_id: int = Field(..., ge=1)
    order_ts: str = Field(..., min_length=10, description="Timestamp formatted as YYYY-MM-DD HH:MM")
    city: Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
    items: int = Field(..., ge=1)
    order_value_inr: float = Field(..., gt=0)
    distance_km: float = Field(..., gt=0)
    prep_time_min: float = Field(..., gt=0)
    rider_load: float = Field(..., ge=0)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: Literal[0, 1]


class SupportAskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)


def _to_dataframe(payload: OrderFeaturesRequest) -> pd.DataFrame:
    return pd.DataFrame([payload.model_dump()])


# -------------------- Endpoints --------------------
@app.get("/")
def root():
    return {"message": "Welcome to the Zomato Order Intelligence Platform API."}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    feature_fields = list(OrderFeaturesRequest.model_fields.keys())
    return {
        "models": {
            "eta": {
                "name": "eta_pipeline",
                "version": ETA_MODEL_VERSION,
                "features": feature_fields,
            },
            "cancel_risk": {
                "name": "cancel_pipeline",
                "version": CANCEL_MODEL_VERSION,
                "threshold": STATE["cancel_threshold"],
                "features": feature_fields,
            },
            "support_assistant": {
                "name": "rag_support_assistant",
                "version": SUPPORT_MODEL_VERSION,
                "similarity_threshold": SUPPORT_SIM_THRESHOLD,
            },
        },
        "monitoring": monitor.snapshot(),
    }


@app.post("/predict/eta")
def predict_eta(payload: OrderFeaturesRequest):
    t0 = time.perf_counter()
    try:
        pipe = STATE["eta_pipeline"]
        if pipe is None:
            raise RuntimeError("ETA pipeline is not loaded.")
        X = _to_dataframe(payload)
        pred = float(pipe.predict(X)[0])
        latency_ms = (time.perf_counter() - t0) * 1000.0
        monitor.log_prediction(
            model_version=ETA_MODEL_VERSION,
            endpoint="/predict/eta",
            prediction=round(pred, 6),
            confidence=None,
            latency_ms=latency_ms,
        )
        return {
            "eta_minutes": pred,
            "model_version": ETA_MODEL_VERSION,
        }
    except Exception as exc:
        monitor.record_error()
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/predict/cancel-risk")
def predict_cancel_risk(payload: OrderFeaturesRequest):
    t0 = time.perf_counter()
    try:
        pipe = STATE["cancel_pipeline"]
        if pipe is None:
            raise RuntimeError("Cancel pipeline is not loaded.")
        X = _to_dataframe(payload)
        prob = float(pipe.predict_proba(X)[0, 1])
        threshold = float(STATE["cancel_threshold"])
        flag = int(prob >= threshold)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        monitor.log_prediction(
            model_version=CANCEL_MODEL_VERSION,
            endpoint="/predict/cancel-risk",
            prediction=flag,
            confidence=prob,
            latency_ms=latency_ms,
            flag=flag,
        )
        return {
            "cancel_probability": prob,
            "flag": flag,
            "threshold": threshold,
            "model_version": CANCEL_MODEL_VERSION,
        }
    except Exception as exc:
        monitor.record_error()
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/support/ask")
def support_ask(payload: SupportAskRequest):
    t0 = time.perf_counter()
    try:
        in_guard = check_input_guardrail(payload.question, use_level2=True)
        if not in_guard["allowed"]:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            monitor.log_prediction(
                model_version=SUPPORT_MODEL_VERSION,
                endpoint="/support/ask",
                prediction="refused",
                confidence=0.0,
                latency_ms=latency_ms,
            )
            return {
                "answer": in_guard["response_message"],
                "refused": True,
                "sources": [],
                "input_guard": {
                    "action": in_guard["action"],
                    "category": in_guard["final_category"],
                },
                "output_guard": {
                    "modified": False,
                    "pii_redacted": {"email": 0, "phone": 0, "card": 0},
                    "removed_urls": [],
                },
            }

        try:
            rag_res = answer_question(
                payload.question,
                threshold=SUPPORT_SIM_THRESHOLD,
                top_k=3,
            )
            raw_answer = rag_res["answer"]
            refused = bool(rag_res["refused"])
            sources = rag_res["retrieved_doc_ids"] if not refused else []
            top_sim = float(rag_res["top_similarity"])
        except Exception:
            # Graceful container fallback if chroma_store/ or HF model files are absent
            raw_answer = REFUSAL_MESSAGE
            refused = True
            sources = []
            top_sim = 0.0

        out_guard = sanitize_output(raw_answer)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        monitor.log_prediction(
            model_version=SUPPORT_MODEL_VERSION,
            endpoint="/support/ask",
            prediction="refused" if refused else "answered",
            confidence=top_sim,
            latency_ms=latency_ms,
        )
        return {
            "answer": out_guard["sanitized_text"],
            "refused": refused,
            "sources": sources,
            "input_guard": {
                "action": in_guard["action"],
                "category": in_guard["final_category"],
            },
            "output_guard": {
                "modified": out_guard["modified"],
                "pii_redacted": out_guard["pii_redacted"],
                "removed_urls": out_guard["removed_urls"],
            },
        }
    except Exception as exc:
        monitor.record_error()
        raise HTTPException(status_code=500, detail=str(exc)) from exc