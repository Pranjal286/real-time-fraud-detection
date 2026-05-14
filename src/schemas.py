"""Pydantic request / response schemas."""
from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class Transaction(BaseModel):
    """One payment event."""
    transaction_id: str = Field(..., min_length=1, max_length=64)
    amount: float = Field(..., ge=0.0, le=1_000_000)
    merchant_category: Literal[
        "grocery", "restaurant", "gas", "online_retail",
        "travel", "entertainment", "utilities", "atm_withdrawal",
    ]
    hour_of_day: int = Field(..., ge=0, le=23)
    device_age_days: int = Field(..., ge=0, le=10_000)
    country_mismatch: bool = False
    card_present: bool = True
    tx_count_24h: int = Field(..., ge=0, le=200)
    avg_amount_30d: float = Field(..., ge=0)
    distance_from_home_km: float = Field(..., ge=0, le=25_000)

    model_config = {
        "json_schema_extra": {
            "example": {
                "transaction_id": "tx_1234",
                "amount": 482.50,
                "merchant_category": "online_retail",
                "hour_of_day": 23,
                "device_age_days": 4,
                "country_mismatch": True,
                "card_present": False,
                "tx_count_24h": 11,
                "avg_amount_30d": 67.20,
                "distance_from_home_km": 8400,
            }
        }
    }


class FactorImpact(BaseModel):
    feature: str
    impact: float
    direction: Literal["raises risk", "lowers risk"]


class ModelBlend(BaseModel):
    xgb: float = Field(..., ge=0.0, le=1.0)
    mlp: float = Field(..., ge=0.0, le=1.0)


class ScoreResponse(BaseModel):
    transaction_id: str
    fraud_probability: float = Field(..., ge=0.0, le=1.0)
    decision: Literal["ALLOW", "REVIEW", "BLOCK"]
    model_blend: ModelBlend
    top_factors: List[FactorImpact]
    latency_ms: int


class ModelInfoResponse(BaseModel):
    model_version: str
    auc: float
    pr_auc: float
    feature_names: List[str]
    global_importance: dict
    trained_at: Optional[str] = None


class MetricsResponse(BaseModel):
    requests_total: int
    fraud_flagged_total: int
    fraud_rate: float
    p50_latency_ms: float
    p95_latency_ms: float
    throughput_per_sec: float
