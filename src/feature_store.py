"""Tiny in-memory feature store.

In production this would be Redis / Tecton / Feast; for the demo it just
caches the most recent per-card running aggregates (tx_count_24h,
avg_amount_30d) so the stream consumer can enrich raw events before scoring.
"""
from __future__ import annotations

import threading
from collections import defaultdict, deque
from time import time
from typing import Any, Dict


class FeatureStore:
    """Thread-safe online feature lookup."""

    def __init__(self, window_24h_sec: int = 86_400):
        self._lock = threading.Lock()
        self._win_24h = window_24h_sec
        # per-card transaction timestamps (last 24h)
        self._tx_times: Dict[str, deque] = defaultdict(deque)
        # rolling 30d running mean of amount (EMA approximation)
        self._ema_amount: Dict[str, float] = defaultdict(lambda: 0.0)
        self._ema_n: Dict[str, int] = defaultdict(int)

    def observe(self, card_id: str, amount: float) -> None:
        now = time()
        with self._lock:
            q = self._tx_times[card_id]
            q.append(now)
            cutoff = now - self._win_24h
            while q and q[0] < cutoff:
                q.popleft()
            n = self._ema_n[card_id] + 1
            alpha = 2.0 / (min(n, 30) + 1)
            self._ema_amount[card_id] = (
                amount if n == 1
                else alpha * amount + (1 - alpha) * self._ema_amount[card_id]
            )
            self._ema_n[card_id] = n

    def lookup(self, card_id: str) -> Dict[str, Any]:
        now = time()
        with self._lock:
            q = self._tx_times.get(card_id, deque())
            cutoff = now - self._win_24h
            tx_count_24h = sum(1 for t in q if t >= cutoff)
            avg_amount_30d = float(self._ema_amount.get(card_id, 0.0))
        return {"tx_count_24h": tx_count_24h,
                "avg_amount_30d": round(avg_amount_30d, 2)}
