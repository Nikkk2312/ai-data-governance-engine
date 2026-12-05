"""Bounce risk score: rule-based estimate of how likely an email is to bounce.

No statistical model is used here and nothing was fitted to data. Each rule
below has a hand-set weight between 0 and 1. The rules that fire for an
address are combined so that every extra risk signal can only raise the score
(1 minus the product of 1 minus each weight). No mail server is contacted.
"""

from __future__ import annotations

import re

import pandas as pd

from engine import columns as cols

# Hand-set rule weights (not learned from data). Only rules that are really
# evaluated are listed here.
FEATURE_WEIGHTS = {
    "disposable_domain": 0.9,
    "role_based": 0.3,
    "syntax_issues": 0.95,
    "catch_all_domain": 0.4,
    "inactive_signal": 0.6,
    "previous_bounce": 0.95,
    "long_local_part": 0.15,
    "numeric_local_part": 0.25,
    "special_chars": 0.2,
    "subdomain_email": 0.15,
    "typo_domain": 0.7,
}

# Score given to an address that trips no rule. A fixed floor, not a measurement.
BASELINE_SCORE = 0.05

METHOD_NOTE = "Hand-set rule weights. No model is fitted and no mail server is contacted."

# Columns this module adds. They never count as input on a second run.
OUTPUT_COLUMNS = ("bounce_probability", "bounce_risk", "bounce_factors")

# Common domain typos
DOMAIN_TYPOS = {
    "gmial.com": "gmail.com", "gmal.com": "gmail.com", "gamil.com": "gmail.com",
    "gnail.com": "gmail.com", "gmaill.com": "gmail.com", "gmail.co": "gmail.com",
    "outlok.com": "outlook.com", "outloo.com": "outlook.com",
    "hotmal.com": "hotmail.com", "hotmial.com": "hotmail.com",
    "yaho.com": "yahoo.com", "yahooo.com": "yahoo.com",
}

# Disposable email domains
DISPOSABLE_DOMAINS = {
    "mailinator.com", "guerrillamail.com", "throwaway.email", "tempmail.com",
    "yopmail.com", "sharklasers.com", "10minutemail.com", "trashmail.com",
    "fakeinbox.com", "dispostable.com", "mailnesia.com", "maildrop.cc",
}

# Role-based prefixes
ROLE_PREFIXES = {
    "info", "admin", "support", "sales", "contact", "help", "noreply",
    "no-reply", "postmaster", "webmaster", "abuse", "billing",
}

# Second-level labels used under country domains: "co.in", "com.br", "ac.uk"
_SECOND_LEVEL = {"co", "com", "org", "net", "ac", "gov", "edu", "or", "ne", "go", "gob", "nic", "res", "ltd", "plc"}

_BOUNCE_WORDS = {"true", "yes", "y", "hard", "bounced", "hard_bounce", "hard bounce"}


def _has_subdomain(domain: str) -> bool:
    """True when the address sits on a subdomain ("mail.northwind.example").

    Country domains with a second level ("northwind.co.in", "northwind.com.br")
    are plain registered domains, not subdomains.
    """
    labels = [part for part in domain.split(".") if part]
    registered = 3 if len(labels) >= 3 and len(labels[-1]) == 2 and labels[-2] in _SECOND_LEVEL else 2
    return len(labels) > registered


def _bounced_before(value) -> bool:
    """True when a bounce column says the address has bounced: a count above 0 or a yes word."""
    if not cols.is_filled(value):
        return False
    if isinstance(value, bool):
        return value
    try:
        return float(value) > 0
    except (TypeError, ValueError):
        return str(value).strip().lower() in _BOUNCE_WORDS


def _risk_level(score: float) -> str:
    if score >= 0.7:
        return "high"
    elif score >= 0.4:
        return "medium"
    elif score >= 0.1:
        return "low"
    return "safe"


def predict_bounce(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Score each email for bounce risk with fixed rules (no model, no network).

    Adds ``bounce_probability`` (0 to 1), ``bounce_risk`` and
    ``bounce_factors``. A row with no email gets no probability and the risk
    label "no_email". Safe to run more than once.
    """
    df = df.copy()

    email_col = cols.primary_email_column(df)
    if not email_col:
        return df, {"error": "No email column found"}

    bounce_cols = [c for c in df.columns
                   if "bounce" in str(c).lower() and c not in OUTPUT_COLUMNS]

    scores = []
    risk_levels = []
    factors_list = []

    for _, row in df.iterrows():
        email = cols.text(row[email_col]).lower()
        if not email:
            scores.append(float("nan"))
            risk_levels.append("no_email")
            factors_list.append("no_email")
            continue

        score, factors = _compute_bounce_score(email, row, bounce_cols)
        scores.append(round(score, 3))
        risk_levels.append(_risk_level(score))
        factors_list.append(", ".join(factors[:3]) if factors else "")

    df["bounce_probability"] = scores
    df["bounce_risk"] = risk_levels
    df["bounce_factors"] = factors_list

    risk_dist = {str(k): int(v) for k, v in pd.Series(risk_levels, dtype=object).value_counts().items()}
    scored = [s for s in scores if s == s]
    avg_score = sum(scored) / len(scored) if scored else 0.0

    report = {
        "total_analyzed": len(df),
        "average_bounce_probability": round(float(avg_score), 3),
        "risk_distribution": risk_dist,
        "high_risk_count": risk_dist.get("high", 0),
        "recommended_suppressions": risk_dist.get("high", 0),
        "model_features_used": len(FEATURE_WEIGHTS),
        "method": "rule_based",
        "note": METHOD_NOTE,
        "rows_without_email": risk_dist.get("no_email", 0),
    }

    return df, report


def _compute_bounce_score(email: str, row: pd.Series, bounce_cols: list = None) -> tuple[float, list[str]]:
    """Bounce risk score for one email (0 to 1) and the rules that fired."""
    if not email or "@" not in email:
        return 0.95, ["invalid_email"]

    if bounce_cols is None:
        bounce_cols = [c for c in row.index if "bounce" in str(c).lower() and c not in OUTPUT_COLUMNS]

    local, domain = email.rsplit("@", 1)
    features_triggered = []

    # Check syntax
    if not re.match(r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$', email):
        features_triggered.append("syntax_issues")

    # Check disposable domain
    if domain in DISPOSABLE_DOMAINS:
        features_triggered.append("disposable_domain")

    # Check role-based
    local_prefix = local.split(".")[0] if "." in local else local
    if local_prefix in ROLE_PREFIXES:
        features_triggered.append("role_based")

    # Check typo domains
    if domain in DOMAIN_TYPOS:
        features_triggered.append("typo_domain")

    # Check long local part
    if len(local) > 40:
        features_triggered.append("long_local_part")

    # Check numeric-only local part
    if re.match(r'^\d+$', local):
        features_triggered.append("numeric_local_part")

    # Check special characters
    if re.search(r'[+!#$%^&*]', local):
        features_triggered.append("special_chars")

    # Check subdomain email
    if _has_subdomain(domain):
        features_triggered.append("subdomain_email")

    # Check for previous bounce indicators in row
    if any(_bounced_before(row[c]) for c in bounce_cols):
        features_triggered.append("previous_bounce")

    # Check catch-all indicators
    if "catch_all_prediction" in row.index and row["catch_all_prediction"] == "likely_catch_all":
        features_triggered.append("catch_all_domain")

    # Check inactive signals
    if "email_activity_risk" in row.index and row["email_activity_risk"] == "high":
        features_triggered.append("inactive_signal")

    if not features_triggered:
        return BASELINE_SCORE, features_triggered

    # Combine so that an extra signal never lowers the result
    clean = 1.0
    for name in features_triggered:
        clean *= 1.0 - FEATURE_WEIGHTS[name]
    return min(1.0 - clean, 1.0), features_triggered


def filter_high_bounce_risk(df: pd.DataFrame, threshold: float = 0.7) -> tuple[pd.DataFrame, dict]:
    """Drop rows whose bounce risk score is at or above the threshold.

    Rows with no email have no score and are kept. Without an email column
    nothing is removed and the report carries an "error".
    """
    if "bounce_probability" not in df.columns:
        df, report = predict_bounce(df)
        if "bounce_probability" not in df.columns:
            return df, {"before": len(df), "after": len(df), "removed": 0, "threshold": threshold,
                        "error": report.get("error", "No email column found")}

    before = len(df)
    try:
        threshold = float(threshold)
    except (TypeError, ValueError):
        return df, {"before": before, "after": before, "removed": 0, "threshold": threshold,
                    "error": f"Threshold must be a number, got {threshold!r}"}
    probability = pd.to_numeric(df["bounce_probability"], errors="coerce")
    df_filtered = df[~(probability >= threshold).to_numpy()].copy()

    return df_filtered, {
        "before": before,
        "after": len(df_filtered),
        "removed": before - len(df_filtered),
        "threshold": threshold,
    }
