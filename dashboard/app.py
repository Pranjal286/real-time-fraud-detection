"""Streamlit live operations dashboard for the fraud-detection service.

Usage:
    streamlit run dashboard/app.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st


API_URL = "http://localhost:8000"
METRICS_FILE = Path("ops/metrics.jsonl")


st.set_page_config(page_title="Fraud Ops Console", page_icon="🛡️", layout="wide")

st.markdown("""
<style>
.metric-card{
    background:#1f1d2e;border-radius:14px;padding:18px;border:1px solid #2c2a44;
}
</style>
""", unsafe_allow_html=True)

st.title("🛡️ Real-Time Fraud Detection — Ops Console")
st.caption(
    "Pranjal Patel's portfolio · XGBoost + PyTorch hybrid · "
    "Live view of the scoring service."
)


# ---------- sidebar ----------
st.sidebar.title("Settings")
st.sidebar.caption("Live metrics auto-refresh every few seconds.")
auto = st.sidebar.toggle("Auto-refresh", value=True)
refresh_secs = st.sidebar.slider("Refresh every (sec)", 2, 15, 4)
window = st.sidebar.slider("Recent events to show", 20, 500, 80)
st.sidebar.divider()
st.sidebar.markdown(f"**API:** `{API_URL}`")


# ---------- fetch ----------
def _safe(get_callable):
    try:
        return get_callable()
    except Exception as e:
        return {"error": str(e)}


metrics = _safe(lambda: requests.get(f"{API_URL}/metrics", timeout=2).json())
info = _safe(lambda: requests.get(f"{API_URL}/model/info", timeout=2).json())


# ---------- KPIs ----------
if "error" in metrics:
    st.error(
        f"API not reachable at {API_URL}. Start it with `uvicorn src.api:app`. "
        f"Then run `python -m src.stream_producer` and `python -m src.stream_consumer`."
    )
    st.stop()

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Requests", f"{metrics['requests_total']:,}")
c2.metric("Flagged", f"{metrics['fraud_flagged_total']:,}",
          f"{metrics['fraud_rate']*100:.2f}% rate")
c3.metric("p50 latency", f"{metrics['p50_latency_ms']:.0f} ms")
c4.metric("p95 latency", f"{metrics['p95_latency_ms']:.0f} ms")
c5.metric("Throughput", f"{metrics['throughput_per_sec']:.1f} /s")

with st.expander("Model info"):
    if "error" not in info:
        st.write(f"**Model version:** `{info['model_version']}`")
        st.write(f"**Trained at:** `{info.get('trained_at','—')}`")
        st.write(f"**Blend AUC:** {info['auc']:.4f}  ·  **PR-AUC:** {info['pr_auc']:.4f}")
        imp = info["global_importance"]
        st.write("**Top global features (mean |SHAP|):**")
        st.dataframe(
            pd.DataFrame({"feature": list(imp.keys())[:8],
                          "importance": list(imp.values())[:8]}),
            use_container_width=True, hide_index=True,
        )


# ---------- recent events ----------
st.subheader("Recent decisions")
if not METRICS_FILE.exists():
    st.info("No scored events yet. Start the producer + consumer.")
else:
    lines = METRICS_FILE.read_text().splitlines()[-window:]
    rows = []
    for ln in lines:
        try:
            rows.append(json.loads(ln))
        except Exception:
            continue
    if rows:
        df = pd.DataFrame(rows)
        df["time"] = pd.to_datetime(df["ts"], unit="s")
        df = df[["time", "tx_id", "decision", "prob", "amount",
                 "merchant", "latency_ms"]].iloc[::-1]

        def color(v):
            return {
                "BLOCK":  "background-color:#3b1822;color:#ff8a98",
                "REVIEW": "background-color:#3b2f12;color:#ffd166",
                "ALLOW":  "background-color:#142c20;color:#7cd8b3",
            }.get(v, "")

        st.dataframe(
            df.style
              .format({"prob": "{:.3f}", "amount": "${:,.2f}",
                       "latency_ms": "{:.0f}"})
              .map(color, subset=["decision"]),
            use_container_width=True, hide_index=True, height=380,
        )

        # ---------- charts ----------
        col1, col2 = st.columns(2)
        with col1:
            counts = df["decision"].value_counts()
            fig = go.Figure(go.Bar(
                x=counts.index, y=counts.values,
                marker_color=["#ff5cb4", "#ffd166", "#3ee8c0"][:len(counts)],
                text=counts.values, textposition="outside",
            ))
            fig.update_layout(title="Decision mix",
                              height=320, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            ts = df.sort_values("time")
            fig2 = go.Figure(go.Scatter(
                x=ts["time"], y=ts["prob"],
                mode="markers",
                marker=dict(
                    color=[{"BLOCK": "#ff5cb4", "REVIEW": "#ffd166",
                            "ALLOW": "#3ee8c0"}.get(d, "#888") for d in ts["decision"]],
                    size=7,
                ),
            ))
            fig2.update_layout(title="Fraud probability over time",
                               height=320, margin=dict(l=10, r=10, t=40, b=10),
                               yaxis_title="P(fraud)")
            st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("Waiting for events…")


# ---------- auto-refresh ----------
if auto:
    time.sleep(refresh_secs)
    st.rerun()
