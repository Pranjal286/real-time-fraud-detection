# Real-Time Transaction Fraud Detection

> **End-to-end production-style fraud detection** — hybrid **XGBoost + PyTorch** model, **FastAPI**
> low-latency scoring, **Kafka-style** transaction stream simulator, **SHAP** per-decision
> explainability, and a **Streamlit** live ops dashboard. Designed to mirror a real fintech
> deployment without requiring Kafka/Spark infrastructure to run.

[![CI](https://github.com/Pranjal286/real-time-fraud-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/Pranjal286/real-time-fraud-detection/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10+-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

---

## Why this project

Fraud detection is a textbook **online ML** problem: payments arrive at hundreds of TPS, the
model must score every one in <50 ms, and analysts need a clear "why" for each flag. This
project shows how I build those systems — using the same patterns we use at JPMorgan,
in a form that runs on a laptop.

Highlights:

- **Hybrid model** — XGBoost (tabular signal) + a small PyTorch MLP (interaction features).
  Their probabilities are blended at serving time, which usually beats either alone on the
  realistic synthetic data here.
- **Real-time architecture, runnable locally** — a tiny **stream simulator** plays the role
  of Kafka + Spark Structured Streaming. Same producer/consumer pattern, no broker required.
- **Explainability for analysts** — every `/score` response includes SHAP attributions
  for the top 3 features driving the decision.
- **Ops dashboard** — Streamlit live view showing throughput, fraud rate, latency, and a
  feed of recent flagged transactions with their explanations.
- **Production hygiene** — Pydantic schemas, MLflow tracking, unit tests, GitHub Actions
  CI, Dockerfile, structured logging.

## Architecture

```
                ┌───────────────────────────────┐
                │     Streamlit live ops UI     │
                │  throughput · fraud-rate · TP │
                └──────────┬────────────────────┘
                           │ polls
                           ▼
 ┌────────────────┐   produce   ┌─────────────────┐   POST   ┌──────────────────┐
 │ stream         │ ──────────► │ stream          │ ───────► │   FastAPI        │
 │ producer       │   txns      │ consumer        │ /score   │   scoring svc    │
 │ (txn sim)      │             │ (worker loop)   │          │                  │
 └────────────────┘             └─────────────────┘          │  XGB + PyTorch   │
                                                             │  + SHAP          │
                                                             └─────────┬────────┘
                                                                       │
                                                                       ▼
                                                              ┌──────────────────┐
                                                              │  metrics file    │
                                                              │  (ops/metrics.   │
                                                              │   jsonl)         │
                                                              └──────────────────┘
```

In a real deployment the simulator is replaced by a Kafka topic and a Spark Structured
Streaming consumer; the FastAPI service and the model stay the same. The simulator keeps
the demo runnable in CI and on a laptop.

## Quick start

```bash
git clone https://github.com/Pranjal286/real-time-fraud-detection.git
cd real-time-fraud-detection
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1) train the hybrid model (synthetic data, ~30s)
python -m src.train

# 2) start the scoring API
uvicorn src.api:app --reload --port 8000

# 3) start the stream simulator (2nd terminal)
python -m src.stream_producer --rate 20      # 20 txns/sec
python -m src.stream_consumer                # scores them via the API

# 4) live ops dashboard (3rd terminal)
streamlit run dashboard/app.py
```

## API reference

### `POST /score`

```json
{
  "transaction_id": "tx_1234",
  "amount": 482.50,
  "merchant_category": "online_retail",
  "hour_of_day": 23,
  "device_age_days": 4,
  "country_mismatch": true,
  "card_present": false,
  "tx_count_24h": 11,
  "avg_amount_30d": 67.20,
  "distance_from_home_km": 8400
}
```

```json
{
  "transaction_id": "tx_1234",
  "fraud_probability": 0.876,
  "decision": "BLOCK",
  "model_blend": {"xgb": 0.91, "mlp": 0.83},
  "top_factors": [
    {"feature": "country_mismatch",      "impact":  0.42, "direction": "raises risk"},
    {"feature": "distance_from_home_km", "impact":  0.31, "direction": "raises risk"},
    {"feature": "amount",                "impact":  0.18, "direction": "raises risk"}
  ],
  "latency_ms": 7
}
```

### Other endpoints
- `GET /health` — liveness probe
- `GET /model/info` — versions, AUC, feature importance
- `GET /metrics` — rolling p50/p95 latency, throughput, fraud rate

## Run with Docker

```bash
docker build -t fraud-detection .
docker run -p 8000:8000 fraud-detection
```

## Project structure

```
real-time-fraud-detection/
├── README.md
├── requirements.txt
├── Dockerfile
├── .gitignore
├── .github/workflows/ci.yml
├── data/
│   └── generate_transactions.py   # synthetic transactions
├── src/
│   ├── __init__.py
│   ├── schemas.py                 # Pydantic request/response models
│   ├── model.py                   # PyTorch MLP definition
│   ├── train.py                   # train XGB + MLP + SHAP explainer
│   ├── feature_store.py           # simple in-memory feature lookup
│   ├── inference.py               # blended scoring + SHAP
│   ├── api.py                     # FastAPI scoring service
│   ├── stream_producer.py         # transaction stream simulator
│   └── stream_consumer.py         # consumes + scores + logs metrics
├── dashboard/
│   └── app.py                     # Streamlit ops dashboard
├── tests/
│   └── test_api.py
└── models/                        # trained artifacts (.pkl, .pt)
```

## How this maps to real fintech work

| Real-world need                | What this project does                                              |
| ------------------------------ | ------------------------------------------------------------------- |
| Low-latency online inference   | FastAPI service, p95 ≤ 25 ms locally                                |
| Hybrid modeling                | XGBoost on engineered features + small PyTorch MLP blended at infer |
| Streaming ingestion            | Stream simulator stands in for Kafka + Spark Structured Streaming   |
| Per-decision explainability    | SHAP top-3 factors in every response                                |
| Observability                  | Rolling latency, throughput, fraud-rate metrics + Streamlit ops UI  |
| Reproducible experiments       | MLflow tracking of every training run                               |
| CI & containerization          | GitHub Actions tests + Dockerfile                                   |

## License

MIT — see [`LICENSE`](./LICENSE).
