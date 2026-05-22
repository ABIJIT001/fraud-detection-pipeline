"""
serving/model_server.py

FastAPI serving endpoint for the fraud classifier.
Simulates Databricks Model Serving — accepts a transaction feature
vector, runs the XGBoost model, and returns a fraud score + decision.

Endpoints:
  POST /score            → score a single transaction
  POST /score/batch      → score up to 1000 transactions
  GET  /health           → liveness probe
  GET  /model/info       → model metadata
  GET  /metrics          → Prometheus-style counters

SLA target: p99 latency < 200ms (same as production Databricks endpoint)

In production: replace with mlflow.pyfunc.load_model() pointed at the
MLflow Model Registry URI, and deploy via Databricks Model Serving REST API.

Usage:
  uvicorn serving.model_server:app --reload --port 8000
  curl -X POST http://localhost:8000/score -H "Content-Type: application/json" \
    -d '{"txn_id":"TXN123","customer_id":"CUST000001","amount":50000,...}'
"""

import os
import sys
import time
import json
import logging
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd
import xgboost as xgb

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR   = os.path.join(ROOT, "data/models")
LOG_DIR     = os.path.join(ROOT, "logs")
os.makedirs(LOG_DIR, exist_ok=True)

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    handlers=[
        logging.FileHandler(os.path.join(LOG_DIR, "model_server.log")),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("fraud_scorer")

# ── Model loading ─────────────────────────────────────────────────────────────

class FraudModel:
    """
    Wrapper around the XGBoost model that handles:
      - Lazy loading (loads once at startup, not per request)
      - Feature alignment (incoming dict → correct column order)
      - Threshold application
      - Latency tracking
    """
    def __init__(self):
        self.model          = None
        self.feature_cols   = []
        self.threshold      = 0.40
        self.model_version  = "unknown"
        self.loaded_at      = None
        self._total_scored  = 0
        self._total_fraud   = 0
        self._total_latency = 0.0

    def load(self):
        model_path   = os.path.join(MODEL_DIR, "fraud_model.json")
        feature_path = os.path.join(MODEL_DIR, "feature_columns.txt")
        thresh_path  = os.path.join(MODEL_DIR, "threshold.txt")

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model not found at {model_path}. "
                "Run: python model/train_model.py"
            )

        self.model = xgb.XGBClassifier()
        self.model.load_model(model_path)

        with open(feature_path) as f:
            self.feature_cols = [line.strip() for line in f if line.strip()]

        if os.path.exists(thresh_path):
            with open(thresh_path) as f:
                self.threshold = float(f.read().strip())

        self.loaded_at     = datetime.utcnow().isoformat()
        self.model_version = os.path.getmtime(model_path)
        log.info(f"Model loaded  |  features: {len(self.feature_cols)}  |  threshold: {self.threshold}")

    def predict(self, feature_dict: dict) -> dict:
        """
        Scores a single transaction.
        Returns fraud_score (0-1), fraud_flag (bool), and decision.
        """
        t0 = time.perf_counter()

        # Align to training feature order — fill missing with 0
        row = {col: feature_dict.get(col, 0) for col in self.feature_cols}
        df  = pd.DataFrame([row])

        # Handle any remaining non-numeric columns
        for col in df.columns:
            if df[col].dtype == object:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

        prob       = float(self.model.predict_proba(df)[0, 1])
        is_fraud   = prob >= self.threshold
        latency_ms = (time.perf_counter() - t0) * 1000

        # Update running counters (used by /metrics endpoint)
        self._total_scored  += 1
        self._total_fraud   += int(is_fraud)
        self._total_latency += latency_ms

        # Decision logic:
        #   score >= 0.80 → BLOCK  (high confidence fraud)
        #   score >= 0.40 → REVIEW (model flagged, send to analyst queue)
        #   score <  0.40 → ALLOW
        if prob >= 0.80:
            decision = "BLOCK"
        elif prob >= self.threshold:
            decision = "REVIEW"
        else:
            decision = "ALLOW"

        return {
            "fraud_score":   round(prob, 6),
            "fraud_flag":    is_fraud,
            "decision":      decision,
            "threshold":     self.threshold,
            "latency_ms":    round(latency_ms, 2),
            "scored_at":     datetime.utcnow().isoformat(),
        }

    def predict_batch(self, records: list[dict]) -> list[dict]:
        """Scores a batch of up to 1000 transactions."""
        df = pd.DataFrame([
            {col: r.get(col, 0) for col in self.feature_cols}
            for r in records
        ])
        for col in df.columns:
            if df[col].dtype == object:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

        probs = self.model.predict_proba(df)[:, 1]

        results = []
        for prob in probs:
            prob = float(prob)
            results.append({
                "fraud_score": round(prob, 6),
                "fraud_flag":  prob >= self.threshold,
                "decision":    "BLOCK" if prob >= 0.80 else ("REVIEW" if prob >= self.threshold else "ALLOW"),
            })
        return results


# ── Global model instance (loaded once at startup) ────────────────────────────
fraud_model = FraudModel()

# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="Fraud Detection Model Server",
    description="XGBoost fraud classifier — simulates Databricks Model Serving",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup_event():
    """Load model at startup so first request isn't slow."""
    try:
        fraud_model.load()
        log.info("Fraud model server ready.")
    except FileNotFoundError as e:
        log.warning(f"Model not found at startup: {e}")
        log.warning("Server will start but /score will return 503 until model is trained.")


# ── Request / response schemas ─────────────────────────────────────────────────

class TransactionRequest(BaseModel):
    """
    Incoming transaction feature vector.
    All feature columns from feature_pipeline.py are listed here.
    """
    txn_id:                str
    customer_id:           str
    amount:                float
    channel:               Optional[str]   = "UNKNOWN"
    country:               Optional[str]   = "IN"
    mcc_code:              Optional[str]   = "5999"
    txn_count_5m:          Optional[float] = 0
    txn_sum_5m:            Optional[float] = 0
    txn_count_1h:          Optional[float] = 0
    txn_sum_1h:            Optional[float] = 0
    unique_merch_1h:       Optional[float] = 0
    txn_count_24h:         Optional[float] = 0
    txn_sum_24h:           Optional[float] = 0
    unique_countries_24h:  Optional[float] = 0
    amount_vs_avg_ratio:   Optional[float] = 1.0
    is_unusual_hour:       Optional[int]   = 0
    is_unusual_channel:    Optional[int]   = 0
    is_foreign_country:    Optional[int]   = 0
    country_change_flag:   Optional[int]   = 0
    foreign_high_amount:   Optional[int]   = 0
    multi_country_24h:     Optional[int]   = 0
    new_device_flag:       Optional[int]   = 0
    is_card_not_present:   Optional[int]   = 0
    cnp_high_risk_mcc:     Optional[int]   = 0
    atm_high_amount:       Optional[int]   = 0
    amount_vs_merch_avg:   Optional[float] = 1.0
    is_high_risk_mcc_flag: Optional[int]   = 0
    rule_risk_score:       Optional[float] = 0.0


class ScoreResponse(BaseModel):
    txn_id:      str
    fraud_score: float
    fraud_flag:  bool
    decision:    str           # ALLOW | REVIEW | BLOCK
    threshold:   float
    latency_ms:  float
    scored_at:   str


class BatchRequest(BaseModel):
    transactions: list[TransactionRequest] = Field(..., max_items=1000)


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    """Liveness probe — used by Databricks Workflow health checks."""
    return {
        "status":     "ok",
        "model_loaded": fraud_model.model is not None,
        "loaded_at":  fraud_model.loaded_at,
    }


@app.get("/model/info")
def model_info():
    """Returns model metadata for observability."""
    if not fraud_model.model:
        raise HTTPException(503, "Model not loaded")
    return {
        "n_features":     len(fraud_model.feature_cols),
        "threshold":      fraud_model.threshold,
        "features":       fraud_model.feature_cols,
        "loaded_at":      fraud_model.loaded_at,
    }


@app.get("/metrics")
def metrics():
    """
    Prometheus-style counters.
    In production: scrape with Grafana → alert on fraud_rate spike or latency breach.
    """
    avg_latency = (
        fraud_model._total_latency / fraud_model._total_scored
        if fraud_model._total_scored > 0 else 0
    )
    return {
        "total_scored":     fraud_model._total_scored,
        "total_fraud_flagged": fraud_model._total_fraud,
        "fraud_rate_pct":   round(
            fraud_model._total_fraud / max(fraud_model._total_scored, 1) * 100, 2
        ),
        "avg_latency_ms":   round(avg_latency, 2),
    }


@app.post("/score", response_model=ScoreResponse)
def score_transaction(txn: TransactionRequest, background_tasks: BackgroundTasks):
    """
    Score a single transaction.
    SLA: p99 < 200ms

    Background task: log the scored event to the feedback Delta table
    so it can be used in the weekly model retraining loop.
    """
    if not fraud_model.model:
        raise HTTPException(503, "Model not loaded. Run: python model/train_model.py")

    features = txn.dict()
    result   = fraud_model.predict(features)

    log.info(
        f"txn={txn.txn_id}  cust={txn.customer_id}  "
        f"amt={txn.amount:.2f}  score={result['fraud_score']:.4f}  "
        f"decision={result['decision']}  latency={result['latency_ms']:.1f}ms"
    )

    # Background task: write to scored_events log for retraining pipeline
    background_tasks.add_task(
        log_scored_event, txn.txn_id, txn.customer_id, result
    )

    return ScoreResponse(txn_id=txn.txn_id, **result)


@app.post("/score/batch")
def score_batch(batch: BatchRequest):
    """
    Score up to 1000 transactions in one call.
    In production: used by the Spark foreachBatch writer in feature_pipeline.py
    to avoid per-row HTTP overhead.
    """
    if not fraud_model.model:
        raise HTTPException(503, "Model not loaded")

    t0      = time.perf_counter()
    records = [t.dict() for t in batch.transactions]
    results = fraud_model.predict_batch(records)
    elapsed = (time.perf_counter() - t0) * 1000

    # Zip txn_ids with results
    output = [
        {"txn_id": r["txn_id"], **res}
        for r, res in zip(records, results)
    ]

    flagged = sum(1 for r in results if r["fraud_flag"])
    log.info(f"Batch scored: {len(records)} txns  |  flagged: {flagged}  |  {elapsed:.1f}ms total")

    return {
        "count":         len(results),
        "flagged":       flagged,
        "total_ms":      round(elapsed, 2),
        "transactions":  output,
    }


# ── Background task ────────────────────────────────────────────────────────────

def log_scored_event(txn_id: str, customer_id: str, result: dict):
    """
    Appends scored events to a JSONL log for retraining feedback.
    In production: writes to Delta Lake 'scored_events' table.
    Analysts later label confirmed fraud → feeds next retraining run.
    """
    log_path = os.path.join(LOG_DIR, "scored_events.jsonl")
    entry = {
        "txn_id":      txn_id,
        "customer_id": customer_id,
        "scored_at":   datetime.utcnow().isoformat(),
        **result,
    }
    with open(log_path, "a") as f:
        f.write(json.dumps(entry) + "\n")
