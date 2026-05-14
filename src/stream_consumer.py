"""Consume the simulated Kafka stream and POST each event to the scoring API.

Usage:
    python -m src.stream_consumer
    python -m src.stream_consumer --api http://localhost:8000
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import requests


STREAM = Path("data/stream/events.jsonl")


def _tail(path: Path):
    """Yield new lines as they get appended (like `tail -f`)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch(exist_ok=True)
    with path.open("r") as f:
        f.seek(0, 2)  # seek to end
        while True:
            line = f.readline()
            if not line:
                time.sleep(0.1)
                continue
            yield line.rstrip("\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", default="http://localhost:8000")
    parser.add_argument("--stream", default=str(STREAM))
    args = parser.parse_args()

    print(f"Consuming from {args.stream}, posting to {args.api}/score …")
    n = 0
    flagged = 0
    started = time.time()
    try:
        for line in _tail(Path(args.stream)):
            if not line.strip():
                continue
            try:
                ev = json.loads(line)
                r = requests.post(f"{args.api}/score", json=ev, timeout=3)
                r.raise_for_status()
                resp = r.json()
            except Exception as e:
                print(f"  skip ({e})")
                continue
            n += 1
            if resp["decision"] != "ALLOW":
                flagged += 1
            if n % 25 == 0:
                rate = n / max(time.time() - started, 1e-6)
                print(f"  scored {n} · flagged {flagged} ({flagged/n:.1%}) · "
                      f"{rate:.1f} req/s · last decision {resp['decision']}")
    except KeyboardInterrupt:
        print(f"\nStopped. Total scored={n}, flagged={flagged}")


if __name__ == "__main__":
    main()
