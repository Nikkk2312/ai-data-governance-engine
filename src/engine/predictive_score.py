"""Predictive lead scoring — ML-inspired scoring using statistical patterns."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd


class PredictiveScorer:
    """Builds a predictive scoring model from historical win/loss patterns."""

    def __init__(self):
        self.feature_weights: dict[str, float] = {}
        self.trained = False
        self.training_stats: dict = {}

    def train(self, df: pd.DataFrame, target_col: str = None) -> dict:
        """Train a predictive model from historical data.

        If target_col is provided, uses it as the win/loss signal.
        Otherwise, uses ICP score or composite score as proxy.
        """
        # Find target column
        if not target_col:
            for col in df.columns:
                if any(k in col.lower() for k in ["won", "converted", "closed", "customer"]):
                    target_col = col
                    break

        # If no explicit target, use top-scored records as positive class
        if not target_col or target_col not in df.columns:
            score_col = self._find_score_col(df)
            if score_col:
                median_score = pd.to_numeric(df[score_col], errors="coerce").median()
                df = df.copy()
                df["_target"] = (pd.to_numeric(df[score_col], errors="coerce") > median_score).astype(int)
                target_col = "_target"
            else:
                return {"error": "No target column found. Provide target_col or ensure a score column exists."}

        target = pd.to_numeric(df[target_col], errors="coerce").fillna(0)
        positive_mask = target > 0

        # Compute feature importance via correlation with target
        numeric_cols = df.select_dtypes(include=["number"]).columns
        numeric_cols = [c for c in numeric_cols if c != target_col and c != "_target"]

        weights = {}
        for col in numeric_cols:
            values = pd.to_numeric(df[col], errors="coerce")
            if values.std() > 0:
                corr = values.corr(target)
                if pd.notna(corr):
                    weights[col] = round(float(corr), 4)

        # Also compute categorical feature importance
        cat_cols = df.select_dtypes(include=["object"]).columns
        for col in cat_cols:
            if df[col].nunique() < 20:
                # One-hot style: check if any value correlates
                top_values = df[col].value_counts().head(5).index
                for val in top_values:
                    indicator = (df[col] == val).astype(float)
                    corr = indicator.corr(target)
                    if pd.notna(corr) and abs(corr) > 0.1:
                        weights[f"{col}={val}"] = round(float(corr), 4)

        # Normalize weights
        if weights:
            max_abs = max(abs(v) for v in weights.values())
            if max_abs > 0:
                weights = {k: round(v / max_abs, 4) for k, v in weights.items()}

        self.feature_weights = weights
        self.trained = True

        # Training stats
        self.training_stats = {
            "trained_at": datetime.now().isoformat(),
            "training_records": len(df),
            "positive_class": int(positive_mask.sum()),
            "negative_class": int((~positive_mask).sum()),
            "features_used": len(weights),
            "top_positive_features": sorted(
                [(k, v) for k, v in weights.items() if v > 0],
                key=lambda x: -x[1]
            )[:5],
            "top_negative_features": sorted(
                [(k, v) for k, v in weights.items() if v < 0],
                key=lambda x: x[1]
            )[:5],
        }

        return self.training_stats

    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        """Score records using the trained model."""
        df = df.copy()

        if not self.trained:
            df["predictive_score"] = 50.0
            df["predictive_tier"] = "unknown"
            return df

        scores = pd.Series(0.0, index=df.index)

        for feature, weight in self.feature_weights.items():
            if "=" in feature:
                # Categorical feature
                col, val = feature.split("=", 1)
                if col in df.columns:
                    scores += (df[col].astype(str) == val).astype(float) * weight
            else:
                # Numeric feature
                if feature in df.columns:
                    values = pd.to_numeric(df[feature], errors="coerce").fillna(0)
                    # Normalize to 0-1 range
                    if values.max() > values.min():
                        normalized = (values - values.min()) / (values.max() - values.min())
                    else:
                        normalized = pd.Series(0.5, index=df.index)
                    scores += normalized * weight

        # Normalize to 0-100
        if scores.max() > scores.min():
            scores = (scores - scores.min()) / (scores.max() - scores.min()) * 100
        else:
            scores = pd.Series(50.0, index=df.index)

        df["predictive_score"] = scores.round(1)

        # Assign tiers
        df["predictive_tier"] = pd.cut(
            df["predictive_score"],
            bins=[-1, 25, 50, 75, 101],
            labels=["low", "medium", "high", "very_high"]
        )

        return df

    def get_model_info(self) -> dict:
        return {
            "trained": self.trained,
            "feature_count": len(self.feature_weights),
            "features": self.feature_weights,
            "training_stats": self.training_stats,
        }

    def _find_score_col(self, df: pd.DataFrame) -> str | None:
        for col in df.columns:
            if "icp_score" in col.lower():
                return col
        for col in df.columns:
            if "score" in col.lower() and "predict" not in col.lower():
                return col
        return None


def auto_score(df: pd.DataFrame, target_col: str = None) -> tuple[pd.DataFrame, dict]:
    """One-shot: train + score in a single call."""
    scorer = PredictiveScorer()
    train_result = scorer.train(df, target_col)

    if "error" in train_result:
        df = df.copy()
        df["predictive_score"] = 50.0
        df["predictive_tier"] = "medium"
        return df, train_result

    df = scorer.score(df)

    summary = {
        "model_info": scorer.get_model_info(),
        "score_distribution": {
            "mean": round(float(df["predictive_score"].mean()), 1),
            "median": round(float(df["predictive_score"].median()), 1),
            "std": round(float(df["predictive_score"].std()), 1),
        },
        "tier_distribution": df["predictive_tier"].value_counts().to_dict() if "predictive_tier" in df.columns else {},
    }

    return df, summary
