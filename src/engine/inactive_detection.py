"""Inactive/dormant email detection — identify emails unlikely to be active."""

from __future__ import annotations

import re
from datetime import datetime

import pandas as pd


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

# Old-style email patterns that suggest dormancy
OLD_PATTERNS = [
    r"^\d{4,}@",             # Just numbers
    r"^[a-z]_[a-z]+\d{4}@", # oldstyle_2005@ pattern
]


def detect_inactive_emails(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Detect potentially inactive/dormant emails.

    Adds columns: email_activity_risk, inactivity_reason
    """
    df = df.copy()

    email_col = None
    for col in df.columns:
        if "email" in col.lower():
            email_col = col
            break

    if not email_col:
        return df, {"error": "No email column found"}

    risks = []
    reasons = []

    for _, row in df.iterrows():
        email = str(row.get(email_col, "")).lower().strip()
        risk, reason = _assess_activity(email, row)
        risks.append(risk)
        reasons.append(reason)

    df["email_activity_risk"] = risks
    df["inactivity_reason"] = reasons

    risk_counts = pd.Series(risks).value_counts().to_dict()

    report = {
        "total_analyzed": len(df),
        "risk_distribution": risk_counts,
        "high_risk_count": risk_counts.get("high", 0),
        "medium_risk_count": risk_counts.get("medium", 0),
        "active_count": risk_counts.get("active", 0),
        "recommended_cleanup": risk_counts.get("high", 0),
    }

    return df, report


def _assess_activity(email: str, row: pd.Series) -> tuple[str, str]:
    """Assess activity risk for a single email."""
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

    # Check for numeric suffixes suggesting old accounts
    if re.search(r'\d{4,}$', local):
        suffix = re.search(r'(\d{4,})$', local).group(1)
        if len(suffix) == 4:
            try:
                year = int(suffix)
                if 1990 <= year <= 2010:
                    return "medium", f"Email contains old year ({year})"
            except ValueError:
                pass

    # Check for date-based signals in the row
    for col_name, val in row.items():
        col_lower = str(col_name).lower()
        if "last_activity" in col_lower or "last_engagement" in col_lower or "last_open" in col_lower:
            if pd.notna(val):
                try:
                    last_date = pd.to_datetime(val)
                    days_inactive = (datetime.now() - last_date).days
                    if days_inactive > 365:
                        return "high", f"No activity in {days_inactive} days"
                    elif days_inactive > 180:
                        return "medium", f"Inactive for {days_inactive} days"
                except (ValueError, TypeError):
                    pass

        # Check bounce indicators
        if "bounce" in col_lower:
            if pd.notna(val) and (str(val).lower() in ["true", "1", "yes", "hard"]):
                return "high", "Previously bounced"

    # Check for suppression indicators
    for col_name, val in row.items():
        if "unsubscribed" in str(col_name).lower() or "opted_out" in str(col_name).lower():
            if pd.notna(val) and str(val).lower() in ["true", "1", "yes"]:
                return "medium", "Unsubscribed/opted out"

    return "active", ""


def filter_inactive(df: pd.DataFrame, remove_risk: str = "high") -> tuple[pd.DataFrame, dict]:
    """Filter out inactive emails."""
    if "email_activity_risk" not in df.columns:
        df, _ = detect_inactive_emails(df)

    before = len(df)

    if remove_risk == "high":
        mask = df["email_activity_risk"] != "high"
    elif remove_risk == "medium":
        mask = ~df["email_activity_risk"].isin(["high", "medium"])
    else:
        mask = df["email_activity_risk"] == "active"

    df_filtered = df[mask].copy()

    return df_filtered, {
        "before": before,
        "after": len(df_filtered),
        "removed": before - len(df_filtered),
    }
