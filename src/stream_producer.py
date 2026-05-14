"""Simulate a Kafka producer by appending transactions to a JSONL queue file.

In production this would publish to a Kafka topic. Here we write one JSON
event per line so the consumer can tail the file.

Usage:
    python -m src.stream_producer --rate 20          # ~20 txns/sec
    python -m src.stream_producer --rate 5 --duration 60
"""
from __future__ import annotations

import argparse
import json
import random
import time
import uuid
from pathlib import Path

import numpy as np

from data.generate_transactions import MERCHANT_CATS


STREAM = Path("data/stream/events.jsonl")


def _make_event(rng: np.random.Generator) -> dict:
    # Simulate roughly 4% fraud rate at the stream level — higher than the training
    # distribution to make the dashboard interesting.
    is_fraudy = rng.uniform(0, 1) < 0.04
    amount = rng.lognormal(mean=4.0 if is_fraudy else 3.4, sigma=1.0)
    return {
        "transaction_id": "tx_" + uuid.uuid4().hex[:10],
        "amount": round(float(min(amount, 25_000)), 2),
        "merchant_category": rng.choice(
            MERCHANT_CATS,
            p=[.20, .18, .12, .18, .08, .07, .12, .05]
            if not is_fraudy else
            [.05, .05, .05, .35, .25, .15, .05, .05],
        ),
        "hour_of_day": int(rng.integers(0, 24)) if not is_fraudy
                       else int(rng.choice([1, 2, 3, 4, 22, 23])),
        "device_age_days": int(rng.integers(0, 1200)) if not is_fraudy
                           else int(rng.integers(0, 20)),
        "country_mismatch": bool(rng.uniform(0, 1) < (0.6 if is_fraudy else 0.05)),
        "card_present": bool(rng.uniform(0, 1) > (0.85 if is_fraudy else 0.42)),
        "tx_count_24h": int(rng.poisson(8 if is_fraudy else 3)),
        "avg_amount_30d": round(float(rng.lognormal(mean=3.6, sigma=0.9)), 2),
        "distance_from_home_km": round(
            float(rng.gamma(2.0, 600 if is_fraudy else 12)), 1
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rate", type=float, default=10.0,
                        help="Target transactions per second.")
    parser.add_argument("--duration", type=int, default=0,
                        help="Stop after N seconds (0 = forever).")
    parser.add_argument("--out", type=str, default=str(STREAM))
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    interval = 1.0 / max(args.rate, 0.1)
    started = time.time()
    n = 0
    print(f"Producing ~{args.rate:.1f} txns/sec to {out} … (Ctrl+C to stop)")
    try:
        with out.open("a") as f:
            while True:
                ev = _make_event(rng)
                f.write(json.dumps(ev) + "\n")
                f.flush()
                n += 1
                if args.duration and (time.time() - started) > args.duration:
                    break
                # Jitter the rate a little
                time.sleep(max(0.0, interval + random.uniform(-interval * 0.2,
                                                              interval * 0.2)))
    except KeyboardInterrupt:
        pass
    print(f"Produced {n} events in {time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
