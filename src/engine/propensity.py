"""Propensity-to-buy scoring — predict purchase likelihood from multiple signals."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd


class PropensityModel:
    """Predicts likelihood of conversion using weighted signal combination."""

    def __init__(self):
        self.signal_weights: dict[str, float] = {}
        self.fitted = False
        self.fit_stats: dict = {}

    def fit(self, df: pd.DataFrame, outcome_col: str = None) -> dict:
        """Fit propensity model from historical data."""
        # Find outcome column
        if not outcome_col:
            for col in df.columns:
                if any(k in col.lower() for k in ["won", "converted", "closed", "purchased", "customer"]):
                    outcome_col = col
                    break

        if not outcome_col or outcome_col not in df.columns:
            # Use ICP score or any score as proxy
            score_col = self._find_score_col(df)
            if score_col:
                df = df.copy()
                median = pd.to_numeric(df[score_col], errors="coerce").median()
                df["_outcome"] = (pd.to_numeric(df[score_col], errors="coerce") > median).astype(int)
                outcome_col = "_outcome"
            else:
                return {"error": "No outcome column found"}

        outcome = pd.to_numeric(df[outcome_col], errors="coerce").fillna(0)

        # Compute signal weights via point-biserial correlation
        weights = {}
        numeric_cols = df.select_dtypes(include=["number"]).columns
        numeric_cols = [c for c in numeric_cols if c != outcome_col and c != "_outcome"]

        for col in numeric_cols:
            values = pd.to_numeric(df[col], errors="coerce")
            if values.std() > 0:
                corr = values.corr(outcome)
                if pd.notna(corr) and abs(corr) > 0.05:
                    weights[col] = round(float(corr), 4)

        # Categorical signals
        cat_cols = df.select_dtypes(include=["object"]).columns
        for col in cat_cols:
            if df[col].nunique() < 15:
                top_vals = df[col].value_counts().head(5).index
                for val in top_vals:
                    indicator = (df[col] == val).astype(float)
                    corr = indicator.corr(outcome)
                    if pd.notna(corr) and abs(corr) > 0.1:
                        weights[f"{col}={val}"] = round(float(corr), 4)

        # Normalize
        if weights:
            max_w = max(abs(v) for v in weights.values())
            if max_w > 0:
                weights = {k: round(v / max_w, 4) for k, v in weights.items()}

        self.signal_weights = weights
        self.fitted = True
        self.fit_stats = {
            "fitted_at": datetime.now().isoformat(),
            "training_records": len(df),
            "positive_rate": round(float(outcome.mean()), 3),
            "signals_used": len(weights),
            "top_positive_signals": sorted(
                [(k, v) for k, v in weights.items() if v > 0], key=lambda x: -x[1]
            )[:5],
            "top_negative_signals": sorted(
                [(k, v) for k, v in weights.items() if v < 0], key=lambda x: x[1]
            )[:5],
        }
        return self.fit_stats

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Score records with propensity-to-buy probability."""
        df = df.copy()

        if not self.fitted:
            df["propensity_score"] = 50.0
            df["propensity_tier"] = "unknown"
            return df

        scores = pd.Series(0.0, index=df.index)

        for signal, weight in self.signal_weights.items():
            if "=" in signal:
                col, val = signal.split("=", 1)
                if col in df.columns:
                    scores += (df[col].astype(str) == val).astype(float) * weight
            else:
                if signal in df.columns:
                    values = pd.to_numeric(df[signal], errors="coerce").fillna(0)
                    if values.max() > values.min():
                        norm = (values - values.min()) / (values.max() - values.min())
                    else:
                        norm = pd.Series(0.5, index=df.index)
                    scores += norm * weight

        # Normalize to 0-100
        if scores.max() > scores.min():
            scores = (scores - scores.min()) / (scores.max() - scores.min()) * 100
        else:
            scores = pd.Series(50.0, index=df.index)

        df["propensity_score"] = scores.round(1)

        # Assign tiers
        df["propensity_tier"] = pd.cut(
            df["propensity_score"],
            bins=[-1, 20, 40, 60, 80, 101],
            labels=["very_low", "low", "medium", "high", "very_high"]
        )

        # Add percentile rank
        df["propensity_percentile"] = df["propensity_score"].rank(pct=True).round(3) * 100

        return df

    def get_model_info(self) -> dict:
        return {
            "fitted": self.fitted,
            "signal_count": len(self.signal_weights),
            "signals": self.signal_weights,
            "fit_stats": self.fit_stats,
        }

    def _find_score_col(self, df: pd.DataFrame) -> str | None:
        for col in df.columns:
            if "icp_score" in col.lower():
                return col
        for col in df.columns:
            if "score" in col.lower():
                return col
        return None


def auto_propensity(df: pd.DataFrame, outcome_col: str = None) -> tuple[pd.DataFrame, dict]:
    """One-shot: fit propensity model and score all records."""
    model = PropensityModel()
    fit_result = model.fit(df, outcome_col)

    if "error" in fit_result:
        df = df.copy()
        df["propensity_score"] = 50.0
        df["propensity_tier"] = "medium"
        return df, fit_result

    df = model.predict(df)

    summary = {
        "model_info": model.get_model_info(),
        "score_stats": {
            "mean": round(float(df["propensity_score"].mean()), 1),
            "median": round(float(df["propensity_score"].median()), 1),
            "std": round(float(df["propensity_score"].std()), 1),
        },
        "tier_distribution": df["propensity_tier"].value_counts().to_dict() if "propensity_tier" in df.columns else {},
    }

    return df, summary
