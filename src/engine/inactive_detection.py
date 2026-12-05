"""Inactive/dormant email detection: flag addresses that are unlikely to be in use.

The checks are offline heuristics: disposable and placeholder domains, the last
activity date when the data has one, bounce and opt-out flags, and a few address
patterns. No mailbox is contacted.
"""

from __future__ import annotations

import re

import pandas as pd

from engine.columns import is_filled, parse_dates, primary_email_column, text


# Indicators of potentially inactive emails
DEFUNCT_DOMAINS = {
    "defunct.com", "example.com", "test.com", "mailinator.com",
    "guerrillamail.com", "throwaway.email", "tempmail.com",
    "yopmail.com", "sharklasers.com", "guerrillamailblock.com",
}

# Domains of companies known to have shut down or been acquired (sample)
ACQUIRED_DOMAINS = {
    "periscope.tv", "vine.co", "myspace.com", "friendster.com",
    "google+.com", "hangouts.google.com",
}

# Old-style email patterns that suggest dormancy.
# An all-digit mailbox name is not one of them: phone-number and account-number
# addresses are ordinary, active mailboxes at several large providers.
OLD_PATTERNS = [
    r"^[a-z]_[a-z]+\d{4}@", # oldstyle_2005@ pattern
]

_ACTIVITY_WORDS = ("last_activity", "last_engagement", "last_open")
_TRUE_WORDS = {"true", "1", "yes", "y", "hard"}

# Risk levels each filter setting removes
_REMOVE_LEVELS = {
    "high": {"high"},
    "medium": {"high", "medium"},
    "all": {"high", "medium", "unknown"},
    "any": {"high", "medium", "unknown"},
    "low": {"high", "medium", "unknown"},
}


def _flag_set(value) -> bool:
    """True for a filled flag: True, "yes", "hard", 1 or 1.0, or any count above zero."""
    if not is_filled(value):
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value > 0
    return text(value).lower() in _TRUE_WORDS


def detect_inactive_emails(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Detect potentially inactive/dormant emails.

    Adds columns: email_activity_risk, inactivity_reason
    """
    df = df.copy()

    # Find the email column (never an engine column such as email_category)
    email_col = primary_email_column(df)

    if email_col is None:
        return df, {"error": "No email column found"}

    # Days since the last activity, per record. Dates may carry a timezone.
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    days_inactive: dict = {}
    for col in df.columns:
        lower = str(col).lower()
        if any(word in lower for word in _ACTIVITY_WORDS) and not isinstance(df[col], pd.DataFrame):
            days_inactive[col] = (now - parse_dates(df[col])).dt.days.tolist()

    risks = []
    reasons = []

    for position, record in enumerate(df.to_dict("records")):
        email = text(record.get(email_col)).lower()
        inactive_for = {col: days[position] for col, days in days_inactive.items()}
        risk, reason = _assess_activity(email, record, inactive_for)
        risks.append(risk)
        reasons.append(reason)

    df["email_activity_risk"] = pd.Series(risks, index=df.index, dtype=object)
    df["inactivity_reason"] = pd.Series(reasons, index=df.index, dtype=object)

    risk_counts = {str(k): int(v) for k, v in pd.Series(risks, dtype=object).value_counts().items()}

    report = {
        "total_analyzed": len(df),
        "email_column": email_col,
        "risk_distribution": risk_counts,
        "high_risk_count": risk_counts.get("high", 0),
        "medium_risk_count": risk_counts.get("medium", 0),
        "active_count": risk_counts.get("active", 0),
        "recommended_cleanup": risk_counts.get("high", 0),
    }

    return df, report


def _assess_activity(email: str, row, days_inactive: dict = None) -> tuple[str, str]:
    """Assess activity risk for a single email.

    ``row`` is the record (a dict or a Series). ``days_inactive`` maps each
    activity date column to the days since that date. When it is left out the
    dates are read from the row.
    """
    if not email or "@" not in email:
        return "unknown", "invalid email"

    local, domain = email.rsplit("@", 1)

    # Check defunct/disposable domains
    if domain in DEFUNCT_DOMAINS:
        return "high", f"Defunct/disposable domain: {domain}"

    if domain in ACQUIRED_DOMAINS:
        return "high", f"Acquired/shutdown domain: {domain}"

    # Check for old patterns
    for pattern in OLD_PATTERNS:
        if re.match(pattern, email):
            return "medium", "Old-style email pattern"

    # Check for very long local parts (often auto-generated)
    if len(local) > 40:
        return "medium", "Unusually long local part (possibly auto-generated)"

    # Check for numeric suffixes suggesting old accounts (a name followed by a year)
    suffix = re.search(r"(?<!\d)(\d{4})$", local)
    if suffix and not local.isdigit():
        year = int(suffix.group(1))
        if 1990 <= year <= 2010:
            return "medium", f"Email contains old year ({year})"

    items = list(row.items())

    if days_inactive is None:
        days_inactive = {}
        now = pd.Timestamp.now(tz="UTC").tz_localize(None)
        for col_name, val in items:
            if any(word in str(col_name).lower() for word in _ACTIVITY_WORDS) and is_filled(val):
                days_inactive[col_name] = (now - parse_dates(pd.Series([val]))).dt.days.iloc[0]

    # Check for date-based signals in the row
    for col_name, val in items:
        col_lower = str(col_name).lower()
        days = days_inactive.get(col_name)
        if days is not None and days == days:  # NaN (no readable date) is skipped
            days = int(days)
            if days > 365:
                return "high", f"No activity in {days} days"
            elif days > 180:
                return "medium", f"Inactive for {days} days"

        # Check bounce indicators
        if "bounce" in col_lower and _flag_set(val):
            return "high", "Previously bounced"

    # Check for suppression indicators
    for col_name, val in items:
        if "unsubscribed" in str(col_name).lower() or "opted_out" in str(col_name).lower():
            if _flag_set(val):
                return "medium", "Unsubscribed/opted out"

    return "active", ""


def filter_inactive(df: pd.DataFrame, remove_risk: str = "high") -> tuple[pd.DataFrame, dict]:
    """Filter out inactive emails.

    ``remove_risk``: "high" removes high risk rows, "medium" removes high and
    medium, "all" keeps only rows rated active. An unknown level, or data
    without an email column, removes nothing and reports an error.
    """
    before = len(df)

    def unchanged(error: str) -> tuple[pd.DataFrame, dict]:
        return df.copy(), {"before": before, "after": before, "removed": 0, "error": error}

    levels = _REMOVE_LEVELS.get(text(remove_risk).lower())
    if levels is None:
        return unchanged(f"Unknown risk level '{remove_risk}'. Options: high, medium, all.")

    if "email_activity_risk" not in df.columns:
        df, report = detect_inactive_emails(df)
        if "error" in report:
            return unchanged(report["error"])

    df_filtered = df[~df["email_activity_risk"].isin(levels)].copy()

    return df_filtered, {
        "before": before,
        "after": len(df_filtered),
        "removed": before - len(df_filtered),
    }
