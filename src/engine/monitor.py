"""Freshness monitoring and decay detection: the 'living pipeline' layer.

Key concepts:
- 90-day cliff: records untouched for 90+ days are ~4x more likely to be stale
- Decay alerts: flag records crossing freshness thresholds
- Quality trend tracking: compare pipeline runs over time
"""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

from engine import columns as cols


def detect_stale_records(
    df: pd.DataFrame,
    date_col: str = "last_modified",
    threshold_days: int = 90,
) -> pd.DataFrame:
    """Flag records that have crossed the staleness threshold.

    Adds ``days_since_update``, ``is_stale`` and ``decay_risk`` (low, medium,
    high, critical). A record with no readable date counts as stale with high
    risk: nobody can show it is fresh. If the list has no date column at all,
    ``df.attrs["monitor"]["date_column"]`` is None so callers can say so.
    """
    df = df.copy()
    if date_col not in df.columns:
        date_col = cols.date_column(df)

    if date_col:
        dates = cols.parse_dates(df[date_col])
        ages = (pd.Timestamp.now(tz="UTC").tz_localize(None) - dates).dt.days
    else:
        ages = pd.Series(float("nan"), index=df.index)

    def risk(age) -> str:
        if pd.isna(age):
            return "high"
        if age > threshold_days * 2:
            return "critical"
        if age > threshold_days:
            return "high"
        if age > threshold_days * 0.7:
            return "medium"
        return "low"

    df["days_since_update"] = pd.Series([None if pd.isna(a) else int(a) for a in ages], index=df.index, dtype=object)
    df["decay_risk"] = pd.Series([risk(a) for a in ages], index=df.index, dtype=object)
    df["is_stale"] = pd.Series([bool(pd.isna(a) or a > threshold_days) for a in ages], index=df.index, dtype=bool)
    df.attrs["monitor"] = {"date_column": date_col, "threshold_days": threshold_days,
                           "records_without_date": int(ages.isna().sum())}
    return df


def generate_decay_report(df: pd.DataFrame) -> dict:
    """Generate a freshness/decay summary report."""
    if "decay_risk" not in df.columns:
        return {"error": "Run detect_stale_records first"}

    total = len(df)
    risk_counts = df["decay_risk"].value_counts().to_dict()
    stale_count = df["is_stale"].sum() if "is_stale" in df.columns else 0

    days_col = "days_since_update"
    avg_age = None
    if days_col in df.columns:
        valid_ages = pd.to_numeric(df[days_col], errors="coerce").dropna()
        if len(valid_ages) > 0:
            avg_age = valid_ages.mean()

    return {
        "total_records": total,
        "stale_records": int(stale_count),
        "stale_percentage": round(stale_count / total * 100, 1) if total > 0 else 0,
        "risk_distribution": {
            "critical": int(risk_counts.get("critical", 0)),
            "high": int(risk_counts.get("high", 0)),
            "medium": int(risk_counts.get("medium", 0)),
            "low": int(risk_counts.get("low", 0)),
        },
        "average_age_days": round(float(avg_age), 1) if avg_age is not None else None,
        "90_day_cliff_breached": int(risk_counts.get("high", 0) + risk_counts.get("critical", 0)),
    }


def compare_pipeline_runs(current_stats: dict, previous_stats: dict | None = None) -> dict:
    """Compare current run to previous run for trend detection."""
    if not previous_stats:
        return {"trend": "baseline", "details": "First run: no comparison available"}

    trends = {}

    # Compare composite scores
    current_score = current_stats.get("avg_composite_score", 0)
    previous_score = previous_stats.get("avg_composite_score", 0)
    score_delta = current_score - previous_score

    if score_delta > 0.05:
        trends["quality"] = "improving"
    elif score_delta < -0.05:
        trends["quality"] = "declining"
    else:
        trends["quality"] = "stable"

    trends["score_delta"] = round(score_delta, 4)

    # Compare stale records
    current_stale = current_stats.get("stale_percentage", 0)
    previous_stale = previous_stats.get("stale_percentage", 0)
    stale_delta = current_stale - previous_stale

    if stale_delta > 5:
        trends["freshness"] = "degrading"
    elif stale_delta < -5:
        trends["freshness"] = "improving"
    else:
        trends["freshness"] = "stable"

    trends["stale_delta"] = round(stale_delta, 1)

    return trends


def generate_monitoring_summary(df: pd.DataFrame, config: dict) -> dict:
    """Generate the full monitoring summary for the dataset."""
    threshold = config.get("scoring", {}).get("rubric", {}).get("currentness", {}).get("stale_threshold_days", 90)

    # Detect staleness
    df_monitored = detect_stale_records(df, threshold_days=threshold)
    decay_report = generate_decay_report(df_monitored)

    # Score distribution (if scored)
    score_summary = {}
    if "composite" in df.columns:
        score_summary = {
            "avg_composite_score": round(float(df["composite"].mean()), 4) if len(df) else 0.0,
            "min_score": round(float(df["composite"].min()), 4) if len(df) else 0.0,
            "max_score": round(float(df["composite"].max()), 4) if len(df) else 0.0,
            "below_threshold": int((df["composite"] < 0.5).sum()),
        }

    if "tier" in df.columns:
        score_summary["tier_distribution"] = df["tier"].value_counts().to_dict()

    return {
        "decay": decay_report,
        "scores": score_summary,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
