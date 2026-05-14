"""Hybrid inference: XGBoost + PyTorch MLP blend with SHAP explanations."""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

import joblib
import numpy as np
import pandas as pd
import torch

from src.model import TabularMLP
from src.schemas import FactorImpact, ModelBlend, Transaction


MODELS = Path("models")

# Pretty-name overrides for one-hot expanded features.
_PRETTY = {
    "merchant_category_grocery": "merchant = grocery",
    "merchant_category_restaurant": "merchant = restaurant",
    "merchant_category_gas": "merchant = gas",
    "merchant_category_online_retail": "merchant = online_retail",
    "merchant_category_travel": "merchant = travel",
    "merchant_category_entertainment": "merchant = entertainment",
    "merchant_category_utilities": "merchant = utilities",
    "merchant_category_atm_withdrawal": "merchant = atm_withdrawal",
}


class FraudModel:
    """Loaded preprocessor + XGB + MLP + SHAP."""

    def __init__(self, models_dir: Path = MODELS) -> None:
        self.preprocessor = joblib.load(models_dir / "preprocessor.pkl")
        self.xgb = joblib.load(models_dir / "xgb.pkl")
        self.explainer = joblib.load(models_dir / "explainer.pkl")
        meta = json.loads((models_dir / "metadata.json").read_text())
        self.feature_names = meta["feature_names"]
        self.model_version = meta["model_version"]
        self.auc = float(meta["auc"])
        self.pr_auc = float(meta["pr_auc"])
        self.global_importance = meta["global_importance"]
        self.trained_at = meta.get("trained_at")
        self.w_xgb = float(meta["blend_weights"]["xgb"])
        self.w_mlp = float(meta["blend_weights"]["mlp"])
        ck = torch.load(models_dir / "mlp.pt", map_location="cpu", weights_only=True)
        self.mlp = TabularMLP(ck["n_features"])
        self.mlp.load_state_dict(ck["state_dict"])
        self.mlp.eval()

    # ----- core scoring -----

    def score(self, tx: Transaction) -> tuple[float, float, float, List[FactorImpact]]:
        """Return (blended_prob, p_xgb, p_mlp, top_factors)."""
        Xt = self._encode([tx])
        p_xgb = float(self.xgb.predict_proba(Xt)[0, 1])
        with torch.no_grad():
            p_mlp = float(
                torch.sigmoid(self.mlp(torch.tensor(Xt, dtype=torch.float32)))[0].item()
            )
        prob = self.w_xgb * p_xgb + self.w_mlp * p_mlp

        shap_vals = self.explainer.shap_values(Xt)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]
        row = np.asarray(shap_vals)[0]
        idx = np.argsort(np.abs(row))[::-1][:3]
        factors = []
        for i in idx:
            name = self.feature_names[i]
            impact = float(row[i])
            factors.append(FactorImpact(
                feature=_PRETTY.get(name, name),
                impact=round(impact, 4),
                direction="raises risk" if impact > 0 else "lowers risk",
            ))
        return prob, p_xgb, p_mlp, factors

    # ----- helpers -----

    def _encode(self, txs: List[Transaction]) -> np.ndarray:
        rows = []
        for t in txs:
            d = t.model_dump()
            d["country_mismatch"] = int(d["country_mismatch"])
            d["card_present"] = int(d["card_present"])
            rows.append(d)
        df = pd.DataFrame(rows)
        Xt = self.preprocessor.transform(df)
        if hasattr(Xt, "toarray"):
            Xt = Xt.toarray()
        return np.asarray(Xt, dtype=np.float32)

    @staticmethod
    def decision(prob: float) -> str:
        if prob >= 0.7: return "BLOCK"
        if prob >= 0.3: return "REVIEW"
        return "ALLOW"

    def blend(self, p_xgb: float, p_mlp: float) -> ModelBlend:
        return ModelBlend(xgb=round(p_xgb, 4), mlp=round(p_mlp, 4))
