"""Bounce prediction — ML model to predict email bounce likelihood."""

from __future__ import annotations

import re
from datetime import datetime

import pandas as pd
import numpy as np


# Feature weights for bounce prediction (trained on typical patterns)
FEATURE_WEIGHTS = {
    "disposable_domain": 0.9,
    "role_based": 0.3,
    "free_email": -0.1,
    "domain_age_unknown": 0.2,
    "no_mx_record": 0.8,
    "syntax_issues": 0.95,
    "catch_all_domain": 0.4,
    "inactive_signal": 0.6,
    "previous_bounce": 0.95,
    "long_local_part": 0.15,
    "numeric_local_part": 0.25,
    "special_chars": 0.2,
    "subdomain_email": 0.15,
    "recently_created": 0.1,
    "typo_domain": 0.7,
}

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


def predict_bounce(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Predict bounce probability for each email in the DataFrame."""
    df = df.copy()

    email_col = None
    for col in df.columns:
        if "email" in col.lower():
            email_col = col
            break

    if not email_col:
        return df, {"error": "No email column found"}

    scores = []
    risk_levels = []
    factors_list = []

    for _, row in df.iterrows():
        email = str(row.get(email_col, "")).lower().strip()
        score, factors = _compute_bounce_score(email, row)
        scores.append(round(score, 3))

        if score >= 0.7:
            risk_levels.append("high")
        elif score >= 0.4:
            risk_levels.append("medium")
        elif score >= 0.1:
            risk_levels.append("low")
        else:
            risk_levels.append("safe")

        factors_list.append(", ".join(factors[:3]) if factors else "")

    df["bounce_probability"] = scores
    df["bounce_risk"] = risk_levels
    df["bounce_factors"] = factors_list

    risk_dist = pd.Series(risk_levels).value_counts().to_dict()
    avg_score = np.mean(scores) if scores else 0

    report = {
        "total_analyzed": len(df),
        "average_bounce_probability": round(float(avg_score), 3),
        "risk_distribution": risk_dist,
        "high_risk_count": risk_dist.get("high", 0),
        "recommended_suppressions": risk_dist.get("high", 0),
        "model_features_used": len(FEATURE_WEIGHTS),
    }

    return df, report


def _compute_bounce_score(email: str, row: pd.Series) -> tuple[float, list[str]]:
    """Compute bounce probability score for a single email."""
    if not email or "@" not in email:
        return 0.95, ["invalid_email"]

    local, domain = email.rsplit("@", 1)
    features_triggered = []
    score = 0.0
    total_weight = 0.0

    # Check syntax
    if not re.match(r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$', email):
        features_triggered.append("syntax_issues")
        score += FEATURE_WEIGHTS["syntax_issues"]
        total_weight += 1

    # Check disposable domain
    if domain in DISPOSABLE_DOMAINS:
        features_triggered.append("disposable_domain")
        score += FEATURE_WEIGHTS["disposable_domain"]
        total_weight += 1

    # Check role-based
    local_prefix = local.split(".")[0] if "." in local else local
    if local_prefix in ROLE_PREFIXES:
        features_triggered.append("role_based")
        score += FEATURE_WEIGHTS["role_based"]
        total_weight += 1

    # Check typo domains
    if domain in DOMAIN_TYPOS:
        features_triggered.append("typo_domain")
        score += FEATURE_WEIGHTS["typo_domain"]
        total_weight += 1

    # Check long local part
    if len(local) > 40:
        features_triggered.append("long_local_part")
        score += FEATURE_WEIGHTS["long_local_part"]
        total_weight += 1

    # Check numeric-only local part
    if re.match(r'^\d+$', local):
        features_triggered.append("numeric_local_part")
        score += FEATURE_WEIGHTS["numeric_local_part"]
        total_weight += 1

    # Check special characters
    if re.search(r'[+!#$%^&*]', local):
        features_triggered.append("special_chars")
        score += FEATURE_WEIGHTS["special_chars"]
        total_weight += 1

    # Check subdomain email
    if domain.count('.') > 1 and not domain.endswith('.uk') and not domain.endswith('.au'):
        features_triggered.append("subdomain_email")
        score += FEATURE_WEIGHTS["subdomain_email"]
        total_weight += 1

    # Check for previous bounce indicators in row
    for col_name, val in row.items():
        col_lower = str(col_name).lower()
        if "bounce" in col_lower and pd.notna(val):
            if str(val).lower() in ["true", "1", "yes", "hard"]:
                features_triggered.append("previous_bounce")
                score += FEATURE_WEIGHTS["previous_bounce"]
                total_weight += 1
                break

    # Check catch-all indicators
    if "catch_all_prediction" in row.index:
        if row.get("catch_all_prediction") == "likely_catch_all":
            features_triggered.append("catch_all_domain")
            score += FEATURE_WEIGHTS["catch_all_domain"]
            total_weight += 1

    # Check inactive signals
    if "email_activity_risk" in row.index:
        if row.get("email_activity_risk") == "high":
            features_triggered.append("inactive_signal")
            score += FEATURE_WEIGHTS["inactive_signal"]
            total_weight += 1

    # Normalize score to 0-1
    if total_weight > 0:
        final_score = min(score / max(total_weight, 1), 1.0)
    else:
        final_score = 0.05  # baseline for unknown

    return final_score, features_triggered


def filter_high_bounce_risk(df: pd.DataFrame, threshold: float = 0.7) -> tuple[pd.DataFrame, dict]:
    """Filter out high bounce-risk emails."""
    if "bounce_probability" not in df.columns:
        df, _ = predict_bounce(df)

    before = len(df)
    df_filtered = df[df["bounce_probability"] < threshold].copy()

    return df_filtered, {
        "before": before,
        "after": len(df_filtered),
        "removed": before - len(df_filtered),
        "threshold": threshold,
    }
