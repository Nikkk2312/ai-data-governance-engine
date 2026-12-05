"""Data quality alerts: threshold checks on one DataFrame.

``run_all_alerts`` runs five checks: completeness, duplicate emails, invalid
emails, stale records and record count. The schema check runs only when a
list of expected columns is passed. Nothing is sent anywhere: the alerts are
returned to the caller.
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd

from engine import columns as cols

# Default alert thresholds.
# Used by run_all_alerts: completeness_min, duplicate_rate_max, stale_rate_max,
# invalid_email_rate_max. The last three keys are kept for callers that read
# this table, but no check in this module uses them yet.
DEFAULT_THRESHOLDS = {
    "completeness_min": 0.70,
    "duplicate_rate_max": 0.10,
    "stale_rate_max": 0.20,
    "invalid_email_rate_max": 0.15,
    "validity_min": 0.80,
    "pii_columns_max": 3,
    "health_score_min": 60,
}

UNUSED_THRESHOLDS = ("validity_min", "pii_columns_max", "health_score_min")

_TRUE_WORDS = {"true", "1", "1.0", "yes", "y", "t"}


def _is_true(value) -> bool:
    """True for a yes flag in any spelling: True, 1, "true", "Yes". Missing is not true."""
    if not cols.is_filled(value):
        return False
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in _TRUE_WORDS


def check_completeness_alert(df: pd.DataFrame, threshold: float = 0.70) -> dict | None:
    """Alert if overall completeness drops below threshold. An empty frame has nothing to measure."""
    total_cells = df.shape[0] * df.shape[1]
    if total_cells == 0:
        return None
    filled_cells = int(df.notna().sum().sum())
    completeness = filled_cells / total_cells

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


def _duplicate_check_column(df: pd.DataFrame):
    """The email column to count repeats in: the normalized copy when there is one."""
    for col in df.columns:
        lower = str(col).lower()
        if "email" in lower and "normalized" in lower:
            return col
    return cols.primary_email_column(df)


def check_duplicate_alert(df: pd.DataFrame, threshold: float = 0.10) -> dict | None:
    """Alert if the share of repeated emails exceeds threshold.

    Only filled emails are counted. Blank cells are not duplicates of each other.
    """
    email_col = _duplicate_check_column(df)

    if not email_col:
        return None

    emails = [cols.text(v).lower() for v in df[email_col]]
    emails = [e for e in emails if e]
    total = len(emails)
    unique = len(set(emails))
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
    invalid = int(df["email_category"].map(lambda v: cols.text(v).lower() == "invalid").sum()) if total else 0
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
    """Alert if stale record rate exceeds threshold.

    The ``is_stale`` flag is read in any form: bool, nullable boolean, 0/1 or
    text such as "True". Missing flags count as not stale.
    """
    if "is_stale" not in df.columns:
        return None

    total = len(df)
    stale = int(df["is_stale"].map(_is_true).sum()) if total else 0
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
    """Alert when expected columns are missing. Extra columns are listed but do not alert."""
    current_cols = set(df.columns)
    expected = set(expected_columns)

    missing = sorted((str(c) for c in expected - current_cols))
    extra = sorted((str(c) for c in current_cols - expected))

    if missing:
        return {
            "type": "schema_drift",
            "severity": "high",
            "message": f"Missing expected columns: {', '.join(missing)}",
            "missing_columns": missing,
            "extra_columns": extra[:10],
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


def run_all_alerts(df: pd.DataFrame, thresholds: dict | None = None,
                   expected_columns: list[str] | None = None) -> list[dict]:
    """Run the alert checks and return the ones that triggered.

    Checks: completeness, duplicate emails, invalid emails, stale records and
    record count (at least one row). The schema check runs only when
    ``expected_columns`` is given.
    """
    t = thresholds or DEFAULT_THRESHOLDS
    alerts = []

    checks = [
        check_completeness_alert(df, t.get("completeness_min", 0.70)),
        check_duplicate_alert(df, t.get("duplicate_rate_max", 0.10)),
        check_invalid_email_alert(df, t.get("invalid_email_rate_max", 0.15)),
        check_stale_alert(df, t.get("stale_rate_max", 0.20)),
        check_volume_anomaly(df, expected_min=1),
    ]
    if expected_columns is not None:
        checks.append(check_schema_drift(df, expected_columns))

    for check in checks:
        if check is not None:
            alerts.append(check)

    return alerts
