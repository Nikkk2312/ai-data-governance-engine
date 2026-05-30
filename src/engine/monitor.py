"""Freshness monitoring and decay detection — the 'living pipeline' layer.

Key concepts:
- 90-day cliff: records untouched for 90+ days are ~4x more likely to be stale
- Decay alerts: flag records crossing freshness thresholds
- Quality trend tracking: compare pipeline runs over time
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd


def detect_stale_records(
    df: pd.DataFrame,
    date_col: str = "last_modified",
    threshold_days: int = 90,
) -> pd.DataFrame:
    """Flag records that have crossed the staleness threshold."""
    df = df.copy()
    now = datetime.now(timezone.utc)

    df["days_since_update"] = None
    df["is_stale"] = False
    df["decay_risk"] = "low"

    for idx in range(len(df)):
        val = df.at[idx, date_col] if date_col in df.columns else None
        if pd.isna(val):
            df.at[idx, "is_stale"] = True
            df.at[idx, "decay_risk"] = "high"
            continue

        try:
            date_val = pd.to_datetime(val)
            if date_val.tzinfo is None:
                date_val = date_val.tz_localize("UTC")
            age_days = (now - date_val).days
            df.at[idx, "days_since_update"] = age_days

            if age_days > threshold_days * 2:
                df.at[idx, "is_stale"] = True
                df.at[idx, "decay_risk"] = "critical"
            elif age_days > threshold_days:
                df.at[idx, "is_stale"] = True
                df.at[idx, "decay_risk"] = "high"
            elif age_days > threshold_days * 0.7:
                df.at[idx, "decay_risk"] = "medium"
            else:
                df.at[idx, "decay_risk"] = "low"
        except (ValueError, TypeError):
            df.at[idx, "is_stale"] = True
            df.at[idx, "decay_risk"] = "high"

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
        valid_ages = df[days_col].dropna()
        if len(valid_ages) > 0:
            avg_age = valid_ages.mean()

    return {
        "total_records": total,
        "stale_records": int(stale_count),
        "stale_percentage": round(stale_count / total * 100, 1) if total > 0 else 0,
        "risk_distribution": {
            "critical": risk_counts.get("critical", 0),
            "high": risk_counts.get("high", 0),
            "medium": risk_counts.get("medium", 0),
            "low": risk_counts.get("low", 0),
        },
        "average_age_days": round(avg_age, 1) if avg_age else None,
        "90_day_cliff_breached": risk_counts.get("high", 0) + risk_counts.get("critical", 0),
    }


def compare_pipeline_runs(current_stats: dict, previous_stats: dict | None = None) -> dict:
    """Compare current run to previous run for trend detection."""
    if not previous_stats:
        return {"trend": "baseline", "details": "First run — no comparison available"}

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
            "avg_composite_score": round(df["composite"].mean(), 4),
            "min_score": round(df["composite"].min(), 4),
            "max_score": round(df["composite"].max(), 4),
            "below_threshold": int((df["composite"] < 0.5).sum()),
        }

    if "tier" in df.columns:
        score_summary["tier_distribution"] = df["tier"].value_counts().to_dict()

    return {
        "decay": decay_report,
        "scores": score_summary,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
