"""Catch-all domain detection — identify domains that accept all emails."""

from __future__ import annotations

import re
import hashlib

import pandas as pd


# Known catch-all domain patterns
KNOWN_CATCH_ALL_INDICATORS = {
    "small_company_domain",  # Small companies often use catch-all
    "custom_domain_no_mx_provider",  # Custom domains without major MX
}

# Major email providers (rarely catch-all)
MAJOR_PROVIDERS = {
    "gmail.com", "outlook.com", "hotmail.com", "yahoo.com", "aol.com",
    "icloud.com", "protonmail.com", "zoho.com", "mail.com",
}

# Known business email providers (usually NOT catch-all)
HOSTED_PROVIDERS_MX = {
    "google", "outlook", "microsoft", "proofpoint", "mimecast",
    "barracuda", "forcepoint",
}


def detect_catch_all(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Detect likely catch-all domains using heuristic analysis.

    Uses statistical analysis of email patterns per domain to predict
    catch-all behavior without SMTP probing.
    """
    df = df.copy()

    email_col = None
    for col in df.columns:
        if "email" in col.lower():
            email_col = col
            break

    if not email_col:
        return df, {"error": "No email column found"}

    # Extract domains and analyze patterns
    df["_domain"] = df[email_col].apply(
        lambda x: str(x).split("@")[1].lower() if pd.notna(x) and "@" in str(x) else ""
    )

    domain_stats = {}
    for domain in df["_domain"].unique():
        if not domain or domain in MAJOR_PROVIDERS:
            continue

        domain_emails = df[df["_domain"] == domain][email_col].dropna()
        if len(domain_emails) < 2:
            continue

        # Analyze local part patterns
        local_parts = [str(e).split("@")[0].lower() for e in domain_emails]
        domain_stats[domain] = _analyze_domain_pattern(local_parts, domain)

    # Apply predictions
    predictions = []
    confidences = []
    reasons = []

    for _, row in df.iterrows():
        domain = row.get("_domain", "")
        if domain in MAJOR_PROVIDERS:
            predictions.append("not_catch_all")
            confidences.append(0.95)
            reasons.append("Major email provider")
        elif domain in domain_stats:
            stats = domain_stats[domain]
            predictions.append(stats["prediction"])
            confidences.append(stats["confidence"])
            reasons.append(stats["reason"])
        else:
            predictions.append("unknown")
            confidences.append(0.0)
            reasons.append("Insufficient data")

    df["catch_all_prediction"] = predictions
    df["catch_all_confidence"] = confidences
    df["catch_all_reason"] = reasons
    df.drop(columns=["_domain"], inplace=True)

    pred_counts = pd.Series(predictions).value_counts().to_dict()

    report = {
        "total_analyzed": len(df),
        "domains_analyzed": len(domain_stats),
        "prediction_distribution": pred_counts,
        "likely_catch_all_domains": [
            d for d, s in domain_stats.items() if s["prediction"] == "likely_catch_all"
        ],
    }

    return df, report


def _analyze_domain_pattern(local_parts: list[str], domain: str) -> dict:
    """Analyze email patterns for a domain to predict catch-all."""
    total = len(local_parts)

    # Indicators of catch-all
    score = 0.0
    reasons = []

    # Check for random/hash-like local parts
    random_count = sum(1 for lp in local_parts if _looks_random(lp))
    random_ratio = random_count / total if total > 0 else 0

    if random_ratio > 0.5:
        score += 0.3
        reasons.append(f"{random_ratio:.0%} random-looking local parts")

    # Check for very diverse patterns (catch-all accepts anything)
    unique_ratio = len(set(local_parts)) / total if total > 0 else 0
    if unique_ratio == 1.0 and total > 3:
        score += 0.2
        reasons.append("All unique local parts")

    # Check for non-name patterns
    non_name = sum(1 for lp in local_parts if not _looks_like_name(lp))
    non_name_ratio = non_name / total if total > 0 else 0
    if non_name_ratio > 0.7:
        score += 0.2
        reasons.append(f"{non_name_ratio:.0%} non-name patterns")

    # Small domains more likely to be catch-all
    if total < 5:
        score += 0.1
        reasons.append("Small domain (few records)")

    # Determine prediction
    if score >= 0.5:
        return {
            "prediction": "likely_catch_all",
            "confidence": min(score, 0.85),
            "reason": "; ".join(reasons),
        }
    elif score >= 0.3:
        return {
            "prediction": "possibly_catch_all",
            "confidence": score,
            "reason": "; ".join(reasons),
        }
    else:
        return {
            "prediction": "not_catch_all",
            "confidence": 1.0 - score,
            "reason": "Normal email patterns",
        }


def _looks_random(local_part: str) -> bool:
    """Check if a local part looks random/hash-like."""
    if len(local_part) > 20:
        return True
    # High entropy (mix of letters and numbers with no pattern)
    if re.match(r'^[a-z0-9]{10,}$', local_part):
        has_letters = any(c.isalpha() for c in local_part)
        has_digits = any(c.isdigit() for c in local_part)
        if has_letters and has_digits:
            return True
    return False


def _looks_like_name(local_part: str) -> bool:
    """Check if local part looks like a person's name."""
    # Common patterns: first.last, firstlast, first_last, f.last
    name_patterns = [
        r'^[a-z]+\.[a-z]+$',        # first.last
        r'^[a-z]+_[a-z]+$',         # first_last
        r'^[a-z]\.[a-z]+$',         # f.last
        r'^[a-z]{2,15}$',           # firstname or lastname only
        r'^[a-z]+-[a-z]+$',         # first-last
    ]
    for pattern in name_patterns:
        if re.match(pattern, local_part):
            return True
    return False


def score_catch_all_risk(prediction: str, confidence: float) -> float:
    """Convert catch-all prediction to a risk score 0-1."""
    if prediction == "likely_catch_all":
        return confidence
    elif prediction == "possibly_catch_all":
        return confidence * 0.5
    elif prediction == "not_catch_all":
        return 0.0
    return 0.5  # unknown
