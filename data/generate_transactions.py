"""Generate a synthetic transaction-stream dataset.

Outputs a CSV with engineered features. Fraud rate ~1.5% — closer to real card
payments than naive 50/50 demos.

Usage:
    python data/generate_transactions.py
    python data/generate_transactions.py --rows 100000 --out data/transactions.csv
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd


MERCHANT_CATS = [
    "grocery", "restaurant", "gas", "online_retail",
    "travel", "entertainment", "utilities", "atm_withdrawal",
]


def make_dataset(n: int, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # Base distributions
    amount = rng.lognormal(mean=3.5, sigma=1.05, size=n).clip(0.5, 25_000).round(2)
    merchant_category = rng.choice(MERCHANT_CATS, size=n,
                                   p=[.20, .18, .12, .18, .08, .07, .12, .05])
    hour_of_day = rng.integers(0, 24, size=n)
    device_age_days = rng.integers(0, 1200, size=n)
    country_mismatch = rng.uniform(0, 1, size=n) < 0.06    # 6% baseline
    card_present = rng.uniform(0, 1, size=n) > 0.42
    tx_count_24h = rng.poisson(3.4, size=n).clip(0, 50)
    avg_amount_30d = rng.lognormal(mean=3.6, sigma=0.9, size=n).clip(1, 5_000).round(2)
    distance_from_home_km = rng.gamma(2.0, 12.0, size=n).clip(0, 18_000).round(1)

    # Latent fraud risk — designed to correlate with features the SHAP plots
    # will surface, while keeping ~1.5% positive rate.
    logit = (
        -6.0
        + 2.2 * country_mismatch.astype(float)
        + 0.0012 * distance_from_home_km
        + 0.00025 * amount
        + 0.55 * (~card_present).astype(float)
        + 0.045 * tx_count_24h
        - 0.0006 * device_age_days
        + np.where(hour_of_day < 5, 0.6, 0.0)
        + np.where(np.isin(merchant_category, ["online_retail", "travel"]), 0.35, 0.0)
        + rng.normal(0, 0.55, n)
    )
    p = 1.0 / (1.0 + np.exp(-logit))
    is_fraud = (rng.uniform(0, 1, n) < p).astype(int)

    df = pd.DataFrame({
        "amount": amount,
        "merchant_category": merchant_category,
        "hour_of_day": hour_of_day.astype(int),
        "device_age_days": device_age_days.astype(int),
        "country_mismatch": country_mismatch.astype(int),
        "card_present": card_present.astype(int),
        "tx_count_24h": tx_count_24h.astype(int),
        "avg_amount_30d": avg_amount_30d,
        "distance_from_home_km": distance_from_home_km,
        "is_fraud": is_fraud,
    })
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=50_000)
    parser.add_argument("--out",  type=str, default="data/transactions.csv")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df = make_dataset(args.rows, seed=args.seed)
    df.to_csv(args.out, index=False)
    rate = df["is_fraud"].mean()
    print(f"Wrote {len(df):,} rows to {args.out} · fraud rate = {rate:.2%}")


if __name__ == "__main__":
    main()
