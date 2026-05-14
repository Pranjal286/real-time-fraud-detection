"""Train the hybrid XGBoost + PyTorch fraud-detection model.

    python -m src.train
    python -m src.train --rows 50000 --epochs 6

Outputs:
    models/preprocessor.pkl
    models/xgb.pkl
    models/mlp.pt
    models/explainer.pkl
    models/metadata.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
import shap
import torch
import torch.nn as nn
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data.generate_transactions import make_dataset
from src.model import TabularMLP


MODELS = Path("models")
DATA = Path("data")
NUMERIC = [
    "amount", "hour_of_day", "device_age_days", "country_mismatch", "card_present",
    "tx_count_24h", "avg_amount_30d", "distance_from_home_km",
]
CATEGORICAL = ["merchant_category"]
TARGET = "is_fraud"


def _df(rows: int, csv_path: Path) -> pd.DataFrame:
    if csv_path.exists():
        d = pd.read_csv(csv_path)
        if len(d) >= rows * 0.9:
            return d
    d = make_dataset(rows)
    DATA.mkdir(exist_ok=True)
    d.to_csv(csv_path, index=False)
    return d


def _train_mlp(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, yte: np.ndarray,
               epochs: int, lr: float = 1e-3) -> TabularMLP:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TabularMLP(Xtr.shape[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    # pos_weight to handle imbalance
    pos = max(1, ytr.sum())
    neg = len(ytr) - pos
    pw = torch.tensor([neg / pos], dtype=torch.float32).to(device)
    crit = nn.BCEWithLogitsLoss(pos_weight=pw)

    Xt = torch.tensor(Xtr, dtype=torch.float32).to(device)
    yt = torch.tensor(ytr, dtype=torch.float32).to(device)
    Xv = torch.tensor(Xte, dtype=torch.float32).to(device)
    yv_arr = yte

    bs = 1024
    n = Xt.shape[0]
    rng = np.random.default_rng(0)
    for ep in range(epochs):
        model.train()
        idx = rng.permutation(n)
        losses = []
        for i in range(0, n, bs):
            j = idx[i:i + bs]
            opt.zero_grad()
            logits = model(Xt[j])
            loss = crit(logits, yt[j])
            loss.backward()
            opt.step()
            losses.append(loss.item())
        model.eval()
        with torch.no_grad():
            val_p = torch.sigmoid(model(Xv)).cpu().numpy()
        auc = roc_auc_score(yv_arr, val_p)
        print(f"  MLP ep {ep+1}/{epochs} · loss {np.mean(losses):.4f} · val AUC {auc:.4f}")
    return model.cpu()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=50_000)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--mlflow-uri", type=str, default="file:./mlruns")
    args = parser.parse_args()

    MODELS.mkdir(exist_ok=True)
    DATA.mkdir(exist_ok=True)

    print(f"[1/6] Loading data (rows~{args.rows:,})…")
    df = _df(args.rows, DATA / "transactions.csv")
    X = df[NUMERIC + CATEGORICAL]
    y = df[TARGET].astype(int).values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    pre = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), CATEGORICAL),
    ])
    Xtr = pre.fit_transform(X_train)
    Xte = pre.transform(X_test)
    if hasattr(Xtr, "toarray"):  # OneHotEncoder may give sparse
        Xtr = Xtr.toarray()
        Xte = Xte.toarray()
    feature_names = NUMERIC + list(
        pre.named_transformers_["cat"].get_feature_names_out(CATEGORICAL)
    )

    # ---- XGBoost ----
    print(f"[2/6] Training XGBoost ({Xtr.shape[0]:,} × {Xtr.shape[1]})…")
    pos_weight = (y_train == 0).sum() / max(1, (y_train == 1).sum())
    xgb_model = xgb.XGBClassifier(
        n_estimators=400, max_depth=5, learning_rate=0.07,
        subsample=0.85, colsample_bytree=0.85,
        objective="binary:logistic", eval_metric="auc",
        scale_pos_weight=pos_weight, tree_method="hist",
        n_jobs=-1, random_state=42,
    )
    xgb_model.fit(Xtr, y_train, eval_set=[(Xte, y_test)], verbose=False)
    p_xgb_te = xgb_model.predict_proba(Xte)[:, 1]
    auc_xgb = roc_auc_score(y_test, p_xgb_te)
    print(f"        XGB val AUC = {auc_xgb:.4f}")

    # ---- PyTorch MLP ----
    print(f"[3/6] Training MLP ({args.epochs} epochs)…")
    mlp = _train_mlp(Xtr.astype(np.float32), y_train.astype(np.float32),
                     Xte.astype(np.float32), y_test, epochs=args.epochs)

    # ---- Blend evaluation ----
    print("[4/6] Evaluating blend…")
    with torch.no_grad():
        p_mlp_te = torch.sigmoid(mlp(torch.tensor(Xte, dtype=torch.float32))).numpy()
    blend = 0.6 * p_xgb_te + 0.4 * p_mlp_te
    auc_blend = roc_auc_score(y_test, blend)
    pr_blend = average_precision_score(y_test, blend)
    print(f"        XGB     AUC={auc_xgb:.4f}")
    print(f"        MLP     AUC={roc_auc_score(y_test, p_mlp_te):.4f}")
    print(f"        BLEND   AUC={auc_blend:.4f}  PR-AUC={pr_blend:.4f}")

    # ---- SHAP for XGB (used at serving time) ----
    print("[5/6] Building SHAP explainer…")
    explainer = shap.TreeExplainer(xgb_model)
    bg = Xtr if Xtr.shape[0] <= 2_000 else Xtr[
        np.random.default_rng(0).choice(Xtr.shape[0], 2_000, replace=False)
    ]
    shap_vals = explainer.shap_values(bg)
    global_imp = (
        pd.Series(np.abs(shap_vals).mean(axis=0), index=feature_names)
        .sort_values(ascending=False).round(5).to_dict()
    )

    # ---- Persist ----
    print("[6/6] Saving artifacts…")
    joblib.dump(pre, MODELS / "preprocessor.pkl")
    joblib.dump(xgb_model, MODELS / "xgb.pkl")
    torch.save({"state_dict": mlp.state_dict(),
                "n_features": Xtr.shape[1]}, MODELS / "mlp.pt")
    joblib.dump(explainer, MODELS / "explainer.pkl")

    metadata = {
        "model_version": "1.0.0",
        "trained_at": dt.datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "feature_names": feature_names,
        "auc": float(auc_blend),
        "auc_xgb": float(auc_xgb),
        "pr_auc": float(pr_blend),
        "global_importance": global_imp,
        "blend_weights": {"xgb": 0.6, "mlp": 0.4},
    }
    (MODELS / "metadata.json").write_text(json.dumps(metadata, indent=2))

    # ---- MLflow log ----
    try:
        mlflow.set_tracking_uri(args.mlflow_uri)
        mlflow.set_experiment("real-time-fraud-detection")
        with mlflow.start_run():
            mlflow.log_params({"rows": args.rows, "epochs": args.epochs})
            mlflow.log_metric("auc_blend", auc_blend)
            mlflow.log_metric("auc_xgb", auc_xgb)
            mlflow.log_metric("pr_auc", pr_blend)
            mlflow.log_artifact(str(MODELS / "metadata.json"))
        print("        MLflow run logged.")
    except Exception as e:  # pragma: no cover
        print(f"        MLflow logging skipped ({e}).")

    print(f"\nDone. Artifacts in {MODELS.resolve()}")


if __name__ == "__main__":
    main()
