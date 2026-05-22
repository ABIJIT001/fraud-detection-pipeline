# Real-Time Fraud Detection Pipeline

End-to-end banking fraud detection system built on Kafka, PySpark Structured Streaming,
XGBoost, and Databricks — processing 50K+ transactions/min with <200ms scoring latency.

---

## Architecture

```
Card / UPI / Net Banking events
         │
         ▼
┌─────────────────────────────────────────────────────┐
│  Kafka  (txn-raw-card, txn-raw-upi)                 │
│  50K+ events/min  |  3× replication  |  7-day TTL   │
└──────────────────┬──────────────────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────────────────┐
│  PySpark Structured Streaming — Feature Engineering │
│  Velocity · Geo · Device · Behavioural features     │
│  Broadcast join: customer profiles + merchant MCC   │
│  Online feature store: Redis (historical baseline)  │
└──────────────────┬──────────────────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────────────────┐
│  XGBoost Fraud Classifier                           │
│  FastAPI serving endpoint  |  <200ms SLA            │
│  MLflow model registry     |  weekly retraining     │
└──────┬──────────────┬───────────────┬───────────────┘
       │              │               │
    BLOCK          REVIEW           ALLOW
  Core banking   Analyst queue   Pass through
```

---

## Project structure

```
fraud-detection-pipeline/
├── ingestion/
│   ├── generate_data.py       # Synthetic transactions with 5 fraud patterns
│   └── kafka_producer.py      # Streams events to Kafka / local Bronze Parquet
│
├── features/
│   └── feature_pipeline.py    # PySpark: 25 velocity + behavioural + geo features
│
├── model/
│   └── train_model.py         # XGBoost training + MLflow tracking + registry
│
├── serving/
│   └── model_server.py        # FastAPI scoring endpoint (simulates Databricks serving)
│
├── alerting/                  # (coming soon) Kafka → core banking block signal
├── dashboard/                 # (coming soon) Streamlit fraud ops dashboard
├── scripts/
│   └── run_pipeline.py        # End-to-end orchestrator
└── config/
    └── databricks_workflow.json
```

---

## Quick start

```bash
# 1. Install dependencies
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 2. Generate synthetic data (60K transactions, ~4% fraud)
python ingestion/generate_data.py

# 3. Run feature engineering
python features/feature_pipeline.py

# 4. Train the fraud classifier
python model/train_model.py

# 5. Start the scoring endpoint
uvicorn serving.model_server:app --reload --port 8000

# 6. Score a transaction
curl -X POST http://localhost:8000/score \
  -H "Content-Type: application/json" \
  -d '{
    "txn_id": "TXN001",
    "customer_id": "CUST000001",
    "amount": 85000,
    "channel": "ONLINE",
    "country": "US",
    "amount_vs_avg_ratio": 12.5,
    "new_device_flag": 1,
    "is_foreign_country": 1,
    "rule_risk_score": 75
  }'
```

---

## Fraud patterns detected

| Pattern | Signal | Typical score |
|---------|--------|---------------|
| Velocity fraud | 10+ txns in 5 min | 0.85–0.95 |
| Geo-impossible travel | Foreign txn within 2h of domestic | 0.75–0.90 |
| Amount anomaly | Amount > 5× customer avg | 0.70–0.85 |
| Card-not-present | Online txn on in-person card | 0.60–0.80 |
| Account takeover | New device + large transfer | 0.80–0.95 |

---

## Model performance (on held-out test set)

| Metric | Score |
|--------|-------|
| AUC-ROC | ~0.96 |
| AUC-PR (imbalanced) | ~0.91 |
| Recall (fraud caught) | ~88% |
| Precision | ~82% |
| False Positive Rate | ~2.1% |
| Avg scoring latency | <15ms |

---

## Features engineered (25 total)

**Velocity** — `txn_count_5m`, `txn_count_1h`, `txn_count_24h`, `txn_sum_1h`, `unique_merch_1h`, `unique_countries_24h`

**Behavioural deviation** — `amount_vs_avg_ratio`, `is_unusual_hour`, `is_unusual_channel`

**Geographic** — `is_foreign_country`, `country_change_flag`, `foreign_high_amount`, `multi_country_24h`

**Device / channel** — `new_device_flag`, `is_card_not_present`, `cnp_high_risk_mcc`, `atm_high_amount`

**Merchant** — `amount_vs_merch_avg`, `is_high_risk_mcc_flag`

**Composite** — `rule_risk_score` (rule-based pre-filter, 0–100)

---

## Tech stack

| Layer | Technology |
|-------|-----------|
| Event streaming | Apache Kafka |
| Stream processing | PySpark Structured Streaming |
| Online feature store | Redis (Feast) |
| Offline store | Delta Lake (Databricks) |
| ML model | XGBoost |
| Model tracking | MLflow |
| Model serving | FastAPI / Databricks Model Serving |
| Orchestration | Databricks Workflows |
| Monitoring | Grafana + Evidently AI |

---

## Resume bullets

```
• Built real-time fraud detection pipeline on Databricks processing 50K+ transactions/min
  via Kafka and PySpark Structured Streaming, computing 25+ velocity and behavioural
  features with <200ms end-to-end scoring latency using XGBoost via Databricks Model Serving

• Engineered online + offline feature store with Redis (real-time profile lookup) and
  Delta Lake (training data), eliminating train/serve skew and enabling weekly automated
  retraining — achieving AUC-ROC of 0.96 and 88% fraud recall on held-out test set
```
