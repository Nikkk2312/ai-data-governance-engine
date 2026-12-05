"""Correlation-weighted lead scoring.

Each field is weighted by its Pearson correlation with an outcome column
(won or lost, converted or not). A record's score is the weighted sum of its
field values, scaled to 0-100 against the range seen in training. This is a
simple statistical ranking, not a trained machine-learning model, and the
score is not a probability.

When the data has no outcome column, the model falls back to "is the existing
score above the median" as its target. The result then only describes which
fields go with a high existing score, and the training stats say so.
"""

from __future__ import annotations

import math
import re
from datetime import datetime

import pandas as pd

from engine.columns import is_filled, is_text_column, text

# Columns this module and the propensity module write. They are never used as inputs.
OUTPUT_COLUMNS = (
    "predictive_score", "predictive_tier", "propensity_score", "propensity_tier", "propensity_percentile",
)

# A column is taken as the outcome when one of these words is a whole word in its name ...
OUTCOME_WORDS = {"won", "win", "converted", "purchased", "customer"}
# ... and none of these is ("closed_lost" is the opposite outcome, "customer_id" is a key).
NOT_OUTCOME_WORDS = {
    "lost", "id", "ids", "key", "date", "time", "at", "on", "name", "count", "number", "num", "reason",
    "since", "type", "segment", "tier", "score", "amount", "value", "email", "phone", "url", "owner",
}

_POSITIVE_VALUES = {
    "1", "true", "yes", "y", "won", "win", "converted", "customer", "purchased", "closed won", "closed_won",
    "closed-won", "closedwon", "success",
}
_NEGATIVE_VALUES = {
    "0", "false", "no", "n", "lost", "loss", "not converted", "closed lost", "closed_lost", "closed-lost",
    "closedlost", "open", "prospect", "lead", "churned", "none",
}

PROXY_NOTE = (
    "No outcome column (won, converted, purchased) was found, so the model was fitted to 'is {column} above "
    "its median'. It shows which fields go with a high {column}. It does not predict real outcomes."
)


def _words(name) -> set[str]:
    """The whole words in a column name: 'closed_won' gives {'closed', 'won'}."""
    return {w for w in re.split(r"[^a-z0-9]+", str(name).lower()) if w}


def _not_a_feature(col) -> bool:
    """True for columns that must not feed the model.

    Record keys ("customer_id") only correlate with the outcome by accident.
    Other outcome columns ("closed_lost" next to "closed_won") would hand the
    model the answer.
    """
    words = _words(col)
    return bool(words & {"id", "ids", "key", "uuid", "guid"}) or bool(words & (OUTCOME_WORDS | {"lost"}))


def _number(value) -> float | None:
    """A statistic as a plain float, or None for NaN and infinity."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) or math.isinf(number) else number


def read_outcome(series: pd.Series) -> pd.Series | None:
    """A column as 1.0 (won) and 0.0 (not won). Missing values count as not won.

    Returns None when a filled value cannot be read as either outcome.
    """
    if pd.api.types.is_bool_dtype(series.dtype):
        return series.astype(float)
    if pd.api.types.is_numeric_dtype(series.dtype):
        numbers = pd.to_numeric(series, errors="coerce")
        return (numbers > 0).astype(float)

    values = []
    for value in series.tolist():
        if not is_filled(value):
            values.append(0.0)
            continue
        if isinstance(value, bool):
            values.append(float(value))
            continue
        key = text(value).lower()
        if key in _POSITIVE_VALUES:
            values.append(1.0)
        elif key in _NEGATIVE_VALUES:
            values.append(0.0)
        else:
            number = _number(key)
            if number is None:
                return None
            values.append(1.0 if number > 0 else 0.0)
    return pd.Series(values, index=series.index, dtype=float)


def find_outcome_column(df: pd.DataFrame) -> str | None:
    """The first column whose name says "outcome" and whose values read as two outcomes."""
    for col in df.columns:
        if col in OUTPUT_COLUMNS:
            continue
        words = _words(col)
        if not (words & OUTCOME_WORDS) or (words & NOT_OUTCOME_WORDS):
            continue
        outcome = read_outcome(df[col])
        if outcome is not None and outcome.nunique() == 2:
            return col
    return None


def find_score_column(df: pd.DataFrame) -> str | None:
    """A numeric score column to stand in for the outcome: icp_score, composite, lead_score, then any *_score."""
    def usable(col) -> bool:
        if col in OUTPUT_COLUMNS:
            return False
        numbers = pd.to_numeric(df[col], errors="coerce")
        return numbers.notna().sum() >= 2 and numbers.nunique() > 1

    names = {str(c).lower(): c for c in df.columns}
    for wanted in ("icp_score", "composite", "lead_score", "score"):
        if wanted in names and usable(names[wanted]):
            return names[wanted]
    for col in df.columns:
        lower = str(col).lower()
        if "icp_score" in lower and usable(col):
            return col
    for col in df.columns:
        if "score" in _words(col) and usable(col):
            return col
    return None


def fit_correlation_model(df: pd.DataFrame, outcome_col: str = None, *, min_numeric_corr: float = 0.0,
                          max_categories: int = 20) -> dict:
    """Fit correlation weights. Returns the model parts, or {"error": ...}.

    Keys: weights, ranges (per numeric feature: low, high, mean), score_range,
    target (the 0/1 outcome), target_column, target_source, note.
    """
    if len(df) < 2:
        return {"error": "At least two records are needed to fit a model."}

    excluded = set(OUTPUT_COLUMNS)
    note = None

    if outcome_col:
        if outcome_col not in df.columns:
            return {"error": f"Outcome column '{outcome_col}' is not in the data."}
        target = read_outcome(df[outcome_col])
        if target is None:
            return {"error": f"Outcome column '{outcome_col}' cannot be read as won or lost. "
                             "Use values such as 1/0, true/false, yes/no or won/lost."}
        target_column, target_source = outcome_col, "column"
    else:
        detected = find_outcome_column(df)
        if detected is not None:
            target = read_outcome(df[detected])
            target_column, target_source = detected, "detected_column"
        else:
            score_col = find_score_column(df)
            if score_col is None:
                return {"error": "No outcome column found. Pass the outcome column, or score the data first."}
            scores = pd.to_numeric(df[score_col], errors="coerce")
            target = (scores > scores.median()).astype(float)
            target_column, target_source = score_col, "proxy_score"
            note = PROXY_NOTE.format(column=score_col)

    excluded.add(target_column)
    if target.nunique() < 2:
        return {"error": f"Column '{target_column}' holds a single outcome. Both won and not won records are needed."}

    weights: dict[str, float] = {}
    ranges: dict[str, dict] = {}

    for col in df.columns:
        if col in excluded or _not_a_feature(col):
            continue
        column = df[col]
        if isinstance(column, pd.DataFrame):
            continue  # repeated column name
        if pd.api.types.is_numeric_dtype(column.dtype) and not pd.api.types.is_bool_dtype(column.dtype):
            values = pd.to_numeric(column, errors="coerce")
            spread = _number(values.std())
            if not spread:
                continue
            corr = _number(values.corr(target))
            if corr is not None and abs(corr) > min_numeric_corr:
                weights[str(col)] = round(corr, 4)
                ranges[str(col)] = {"low": float(values.min()), "high": float(values.max()),
                                    "mean": float(values.mean())}
        elif is_text_column(column) and column.nunique() < max_categories:
            # One-hot style: does any common value go with the outcome
            for val in column.value_counts().head(5).index:
                indicator = (column == val).astype(float)
                corr = _number(indicator.corr(target))
                if corr is not None and abs(corr) > 0.1:
                    weights[f"{col}={val}"] = round(corr, 4)

    # Normalize weights
    if weights:
        max_abs = max(abs(v) for v in weights.values())
        if max_abs > 0:
            weights = {k: round(v / max_abs, 4) for k, v in weights.items()}

    raw = raw_scores(df, weights, ranges)
    return {
        "weights": weights,
        "ranges": ranges,
        "score_range": (float(raw.min()), float(raw.max())),
        "target": target,
        "target_column": target_column,
        "target_source": target_source,
        "note": note,
    }


def raw_scores(df: pd.DataFrame, weights: dict, ranges: dict) -> pd.Series:
    """The weighted sum for each record, before scaling to 0-100.

    Numeric fields are scaled with the range seen in training, so a record's
    score does not depend on which other records are scored with it. A missing
    value counts as the training average.
    """
    scores = pd.Series(0.0, index=df.index)
    for feature, weight in weights.items():
        if feature in ranges:
            low, high, mean = ranges[feature]["low"], ranges[feature]["high"], ranges[feature]["mean"]
            width = high - low
            neutral = (mean - low) / width if width > 0 else 0.5
            if feature in df.columns and width > 0:
                values = pd.to_numeric(df[feature], errors="coerce")
                normalized = ((values - low) / width).clip(0, 1).fillna(neutral)
            else:
                normalized = pd.Series(neutral, index=df.index)
            scores = scores + normalized * weight
        elif "=" in feature:
            col, val = feature.split("=", 1)
            if col in df.columns:
                scores = scores + (df[col].astype(str) == val).astype(float) * weight
    return scores


def scale_scores(raw: pd.Series, score_range: tuple) -> pd.Series:
    """Raw scores on a 0-100 scale, using the range seen in training."""
    low, high = score_range
    if high > low:
        return ((raw - low) / (high - low) * 100).clip(0, 100).round(1)
    return pd.Series(50.0, index=raw.index)


def tier_labels(scores: pd.Series, bins: list, labels: list) -> pd.Series:
    """Tier names for scores, as plain text."""
    return pd.cut(scores, bins=bins, labels=labels).astype(object)


def score_stats(scores: pd.Series) -> dict:
    """Mean, median and spread without NaN. The spread of fewer than two scores is 0."""
    values = pd.to_numeric(scores, errors="coerce").dropna()
    if len(values) == 0:
        return {"mean": None, "median": None, "std": None}
    return {
        "mean": round(float(values.mean()), 1),
        "median": round(float(values.median()), 1),
        "std": round(float(values.std()), 1) if len(values) > 1 else 0.0,
    }


def _top(weights: dict, positive: bool) -> list:
    picked = [(k, v) for k, v in weights.items() if (v > 0 if positive else v < 0)]
    return sorted(picked, key=lambda item: -item[1] if positive else item[1])[:5]


class PredictiveScorer:
    """Scores records with correlation weights learned from win/loss history."""

    def __init__(self):
        self.feature_weights: dict[str, float] = {}
        self.feature_ranges: dict[str, dict] = {}
        self.score_range: tuple = (0.0, 0.0)
        self.trained = False
        self.training_stats: dict = {}

    def train(self, df: pd.DataFrame, target_col: str = None) -> dict:
        """Fit the weights from historical data.

        If target_col is given it is the win/loss signal (1/0, true/false or
        won/lost). Otherwise a column named for an outcome is looked for, and
        failing that the ICP or composite score stands in ("above the median").
        The stand-in is flagged in the returned stats and is not used as a feature.
        """
        model = fit_correlation_model(df, target_col, min_numeric_corr=0.0, max_categories=20)
        if "error" in model:
            return {"error": model["error"]}

        self.feature_weights = model["weights"]
        self.feature_ranges = model["ranges"]
        self.score_range = model["score_range"]
        self.trained = True

        positive_mask = model["target"] > 0
        self.training_stats = {
            "trained_at": datetime.now().isoformat(),
            "training_records": len(df),
            "positive_class": int(positive_mask.sum()),
            "negative_class": int((~positive_mask).sum()),
            "features_used": len(self.feature_weights),
            "top_positive_features": _top(self.feature_weights, True),
            "top_negative_features": _top(self.feature_weights, False),
            "target_column": model["target_column"],
            "target_source": model["target_source"],
        }
        if model["note"]:
            self.training_stats["note"] = model["note"]

        return self.training_stats

    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        """Score records using the trained model."""
        df = df.copy()

        if not self.trained:
            df["predictive_score"] = 50.0
            df["predictive_tier"] = "unknown"
            return df

        raw = raw_scores(df, self.feature_weights, self.feature_ranges)
        df["predictive_score"] = scale_scores(raw, self.score_range)

        # Assign tiers
        df["predictive_tier"] = tier_labels(
            df["predictive_score"], [-1, 25, 50, 75, 101], ["low", "medium", "high", "very_high"]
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
        return find_score_column(df)


def auto_score(df: pd.DataFrame, target_col: str = None,
               scorer: PredictiveScorer = None) -> tuple[pd.DataFrame, dict]:
    """One-shot: train + score in a single call.

    Pass ``scorer`` to keep the trained model. When no model can be fitted the
    records get the neutral score 50 with tier "unknown" and the reason is
    returned under "error".
    """
    scorer = scorer or PredictiveScorer()
    train_result = scorer.train(df, target_col)

    if "error" in train_result:
        df = df.copy()
        df["predictive_score"] = 50.0
        df["predictive_tier"] = "unknown"
        return df, train_result

    df = scorer.score(df)

    summary = {
        "model_info": scorer.get_model_info(),
        "score_distribution": score_stats(df["predictive_score"]),
        "tier_distribution": df["predictive_tier"].value_counts().to_dict() if "predictive_tier" in df.columns else {},
    }
    if train_result.get("note"):
        summary["note"] = train_result["note"]

    return df, summary
