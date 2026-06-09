"""Data quality alerts — threshold-based monitoring and alerting."""

from __future__ import annotations

from datetime import datetime

import pandas as pd


# Default alert thresholds
DEFAULT_THRESHOLDS = {
    "completeness_min": 0.70,
    "validity_min": 0.80,
    "duplicate_rate_max": 0.10,
    "stale_rate_max": 0.20,
    "invalid_email_rate_max": 0.15,
    "pii_columns_max": 3,
    "health_score_min": 60,
}


def check_completeness_alert(df: pd.DataFrame, threshold: float = 0.70) -> dict | None:
    """Alert if overall completeness drops below threshold."""
    total_cells = df.shape[0] * df.shape[1]
    filled_cells = df.notna().sum().sum()
    completeness = filled_cells / total_cells if total_cells > 0 else 0

    if completeness < threshold:
        return {
            "type": "completeness",
            "severity": "high" if completeness < threshold * 0.7 else "medium",
            "message": f"Data completeness is {completeness:.1%} (threshold: {threshold:.0%})",
            "value": round(completeness, 3),
            "threshold": threshold,
            "triggered_at": datetime.now().isoformat(),
        }
    return None


def check_duplicate_alert(df: pd.DataFrame, threshold: float = 0.10) -> dict | None:
    """Alert if duplicate rate exceeds threshold."""
    email_col = None
    for col in df.columns:
        if "email" in col.lower() and "normalized" in col.lower():
            email_col = col
            break

    if not email_col:
        return None

    total = len(df)
    unique = df[email_col].nunique()
    dup_rate = 1 - (unique / total) if total > 0 else 0

    if dup_rate > threshold:
        return {
            "type": "duplicates",
            "severity": "high" if dup_rate > threshold * 2 else "medium",
            "message": f"Duplicate rate is {dup_rate:.1%} (threshold: {threshold:.0%})",
            "value": round(dup_rate, 3),
            "threshold": threshold,
            "triggered_at": datetime.now().isoformat(),
        }
    return None


def check_invalid_email_alert(df: pd.DataFrame, threshold: float = 0.15) -> dict | None:
    """Alert if invalid email rate exceeds threshold."""
    if "email_category" not in df.columns:
        return None

    total = len(df)
    invalid = len(df[df["email_category"] == "invalid"])
    rate = invalid / total if total > 0 else 0

    if rate > threshold:
        return {
            "type": "invalid_emails",
            "severity": "high" if rate > threshold * 2 else "medium",
            "message": f"Invalid email rate is {rate:.1%} ({invalid} records, threshold: {threshold:.0%})",
            "value": round(rate, 3),
            "threshold": threshold,
            "triggered_at": datetime.now().isoformat(),
        }
    return None


def check_stale_alert(df: pd.DataFrame, threshold: float = 0.20) -> dict | None:
    """Alert if stale record rate exceeds threshold."""
    if "is_stale" not in df.columns:
        return None

    total = len(df)
    stale = df["is_stale"].sum() if df["is_stale"].dtype == bool else 0
    rate = stale / total if total > 0 else 0

    if rate > threshold:
        return {
            "type": "stale_records",
            "severity": "high" if rate > threshold * 2 else "medium",
            "message": f"Stale record rate is {rate:.1%} ({stale} records, threshold: {threshold:.0%})",
            "value": round(rate, 3),
            "threshold": threshold,
            "triggered_at": datetime.now().isoformat(),
        }
    return None


def check_schema_drift(df: pd.DataFrame, expected_columns: list[str]) -> dict | None:
    """Alert on schema drift — missing or unexpected columns."""
    current_cols = set(df.columns)
    expected = set(expected_columns)

    missing = expected - current_cols
    extra = current_cols - expected

    if missing:
        return {
            "type": "schema_drift",
            "severity": "high",
            "message": f"Missing expected columns: {', '.join(sorted(missing))}",
            "missing_columns": sorted(missing),
            "extra_columns": sorted(extra)[:10],
            "triggered_at": datetime.now().isoformat(),
        }
    return None


def check_volume_anomaly(df: pd.DataFrame, expected_min: int = 10, expected_max: int | None = None) -> dict | None:
    """Alert on unexpected record count."""
    count = len(df)

    if count < expected_min:
        return {
            "type": "volume_anomaly",
            "severity": "high",
            "message": f"Record count ({count}) below minimum threshold ({expected_min})",
            "value": count,
            "threshold": expected_min,
            "triggered_at": datetime.now().isoformat(),
        }

    if expected_max and count > expected_max:
        return {
            "type": "volume_anomaly",
            "severity": "medium",
            "message": f"Record count ({count}) exceeds maximum threshold ({expected_max})",
            "value": count,
            "threshold": expected_max,
            "triggered_at": datetime.now().isoformat(),
        }
    return None


def run_all_alerts(df: pd.DataFrame, thresholds: dict | None = None) -> list[dict]:
    """Run all alert checks and return triggered alerts."""
    t = thresholds or DEFAULT_THRESHOLDS
    alerts = []

    checks = [
        check_completeness_alert(df, t.get("completeness_min", 0.70)),
        check_duplicate_alert(df, t.get("duplicate_rate_max", 0.10)),
        check_invalid_email_alert(df, t.get("invalid_email_rate_max", 0.15)),
        check_stale_alert(df, t.get("stale_rate_max", 0.20)),
        check_volume_anomaly(df, expected_min=1),
    ]

    for check in checks:
        if check is not None:
            alerts.append(check)

    return alerts
