"""FastAPI service for the fraud-detection model.

Run:
    uvicorn src.api:app --reload --port 8000

Docs: http://localhost:8000/docs
"""
from __future__ import annotations

import collections
import json
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from src.inference import FraudModel
from src.schemas import (
    MetricsResponse, ModelInfoResponse, ScoreResponse, Transaction,
)


# ---------- in-memory metrics (rolling) ----------
class _Metrics:
    def __init__(self, window: int = 2_000) -> None:
        self.latencies = collections.deque(maxlen=window)
        self.times = collections.deque(maxlen=window)
        self.requests = 0
        self.flagged = 0

    def record(self, latency_ms: int, flagged: bool) -> None:
        self.requests += 1
        if flagged: self.flagged += 1
        self.latencies.append(latency_ms)
        self.times.append(time.time())

    def snapshot(self) -> MetricsResponse:
        lat = sorted(self.latencies) if self.latencies else [0]
        p50 = lat[int(0.5 * (len(lat) - 1))]
        p95 = lat[int(0.95 * (len(lat) - 1))]
        tps = 0.0
        if len(self.times) >= 2:
            span = max(self.times[-1] - self.times[0], 1e-6)
            tps = len(self.times) / span
        return MetricsResponse(
            requests_total=self.requests,
            fraud_flagged_total=self.flagged,
            fraud_rate=round(self.flagged / max(1, self.requests), 4),
            p50_latency_ms=float(p50),
            p95_latency_ms=float(p95),
            throughput_per_sec=round(tps, 2),
        )


MODEL: FraudModel | None = None
METRICS = _Metrics()
METRICS_FILE = Path("ops/metrics.jsonl")


@asynccontextmanager
async def lifespan(app: FastAPI):
    global MODEL
    if not (Path("models") / "xgb.pkl").exists():
        raise RuntimeError(
            "Model artifacts not found. Run `python -m src.train` first."
        )
    MODEL = FraudModel()
    METRICS_FILE.parent.mkdir(exist_ok=True)
    yield
    MODEL = None


app = FastAPI(
    title="Real-Time Fraud Detection API",
    description=(
        "Scores card transactions with a hybrid XGBoost + PyTorch model "
        "and returns SHAP-based explanations per decision."
    ),
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


# ---------- routes ----------

@app.get("/health", tags=["meta"])
def health() -> dict:
    return {"status": "ok"}


@app.get("/model/info", response_model=ModelInfoResponse, tags=["meta"])
def model_info() -> ModelInfoResponse:
    assert MODEL is not None
    return ModelInfoResponse(
        model_version=MODEL.model_version,
        auc=MODEL.auc,
        pr_auc=MODEL.pr_auc,
        feature_names=MODEL.feature_names,
        global_importance=MODEL.global_importance,
        trained_at=MODEL.trained_at,
    )


@app.get("/metrics", response_model=MetricsResponse, tags=["meta"])
def metrics() -> MetricsResponse:
    return METRICS.snapshot()


@app.post("/score", response_model=ScoreResponse, tags=["scoring"])
def score(tx: Transaction) -> ScoreResponse:
    if MODEL is None:
        raise HTTPException(503, "Model not loaded")
    t0 = time.perf_counter()
    prob, p_xgb, p_mlp, factors = MODEL.score(tx)
    decision = MODEL.decision(prob)
    latency_ms = int((time.perf_counter() - t0) * 1000)
    METRICS.record(latency_ms, flagged=decision != "ALLOW")
    # append to ops log for the dashboard
    try:
        with METRICS_FILE.open("a") as f:
            f.write(json.dumps({
                "ts": time.time(),
                "tx_id": tx.transaction_id,
                "prob": round(prob, 4),
                "decision": decision,
                "amount": tx.amount,
                "merchant": tx.merchant_category,
                "latency_ms": latency_ms,
            }) + "\n")
    except Exception:
        pass
    return ScoreResponse(
        transaction_id=tx.transaction_id,
        fraud_probability=round(prob, 4),
        decision=decision,
        model_blend=MODEL.blend(p_xgb, p_mlp),
        top_factors=factors,
        latency_ms=latency_ms,
    )


@app.post("/score/batch", tags=["scoring"])
def score_batch(txs: list[Transaction]) -> list[ScoreResponse]:
    return [score(t) for t in txs]
