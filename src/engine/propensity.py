"""Propensity scoring: rank records by how closely they resemble past wins.

Uses the same correlation weights as ``engine.predictive_score``. The score is
a 0-100 rank against the range seen when the model was fitted. It is not a
calibrated probability of purchase.
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd

from engine.predictive_score import (
    find_score_column,
    fit_correlation_model,
    raw_scores,
    scale_scores,
    score_stats,
    tier_labels,
)


class PropensityModel:
    """Ranks records by a weighted combination of the signals that went with past wins."""

    def __init__(self):
        self.signal_weights: dict[str, float] = {}
        self.signal_ranges: dict[str, dict] = {}
        self.score_range: tuple = (0.0, 0.0)
        self.fitted = False
        self.fit_stats: dict = {}

    def fit(self, df: pd.DataFrame, outcome_col: str = None) -> dict:
        """Fit the signal weights from historical data.

        ``outcome_col`` holds the outcome (1/0, true/false or won/lost). Without
        it a column named for an outcome is looked for, and failing that an
        existing score stands in ("above the median"), which is flagged in the
        returned stats.
        """
        model = fit_correlation_model(df, outcome_col, min_numeric_corr=0.05, max_categories=15)
        if "error" in model:
            return {"error": model["error"]}

        weights = model["weights"]
        self.signal_weights = weights
        self.signal_ranges = model["ranges"]
        self.score_range = model["score_range"]
        self.fitted = True
        self.fit_stats = {
            "fitted_at": datetime.now().isoformat(),
            "training_records": len(df),
            "positive_rate": round(float(model["target"].mean()), 3),
            "signals_used": len(weights),
            "top_positive_signals": sorted(
                [(k, v) for k, v in weights.items() if v > 0], key=lambda x: -x[1]
            )[:5],
            "top_negative_signals": sorted(
                [(k, v) for k, v in weights.items() if v < 0], key=lambda x: x[1]
            )[:5],
            "target_column": model["target_column"],
            "target_source": model["target_source"],
        }
        if model["note"]:
            self.fit_stats["note"] = model["note"]
        return self.fit_stats

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Score records with a 0-100 propensity rank (not a probability)."""
        df = df.copy()

        if not self.fitted:
            df["propensity_score"] = 50.0
            df["propensity_tier"] = "unknown"
            return df

        raw = raw_scores(df, self.signal_weights, self.signal_ranges)
        df["propensity_score"] = scale_scores(raw, self.score_range)

        # Assign tiers
        df["propensity_tier"] = tier_labels(
            df["propensity_score"], [-1, 20, 40, 60, 80, 101], ["very_low", "low", "medium", "high", "very_high"]
        )

        # Add percentile rank within the records scored together
        df["propensity_percentile"] = (df["propensity_score"].rank(pct=True) * 100).round(1)

        return df

    def get_model_info(self) -> dict:
        return {
            "fitted": self.fitted,
            "signal_count": len(self.signal_weights),
            "signals": self.signal_weights,
            "fit_stats": self.fit_stats,
        }

    def _find_score_col(self, df: pd.DataFrame) -> str | None:
        return find_score_column(df)


def auto_propensity(df: pd.DataFrame, outcome_col: str = None,
                    model: PropensityModel = None) -> tuple[pd.DataFrame, dict]:
    """One-shot: fit propensity model and score all records.

    When no model can be fitted the records get the neutral score 50 with tier
    "unknown" and the reason is returned under "error".
    """
    model = model or PropensityModel()
    fit_result = model.fit(df, outcome_col)

    if "error" in fit_result:
        df = df.copy()
        df["propensity_score"] = 50.0
        df["propensity_tier"] = "unknown"
        return df, fit_result

    df = model.predict(df)

    summary = {
        "model_info": model.get_model_info(),
        "score_stats": score_stats(df["propensity_score"]),
        "tier_distribution": df["propensity_tier"].value_counts().to_dict() if "propensity_tier" in df.columns else {},
    }
    if fit_result.get("note"):
        summary["note"] = fit_result["note"]

    return df, summary
