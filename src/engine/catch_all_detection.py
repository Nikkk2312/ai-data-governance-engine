"""Catch-all domain hint: guess which domains may accept any address.

This is a pattern heuristic over the addresses already in the list. No mail
server is asked and no DNS record is read, so the result is a hint, not a
verification. The "confidence" is a rule score, not a measured probability.

A domain is flagged only when its addresses look machine made (random or
not name-like). Having few records, or all different addresses, is normal
for any company and never flags a domain on its own.
"""

from __future__ import annotations

import re

import pandas as pd

from engine import columns as cols

METHOD_NOTE = "Pattern heuristic over the addresses in this list. No mail server or DNS record is checked."

# Labels kept for callers that import them. No check in this module uses them.
KNOWN_CATCH_ALL_INDICATORS = {
    "small_company_domain",
    "custom_domain_no_mx_provider",
}

# Major email providers (rarely catch-all)
MAJOR_PROVIDERS = {
    "gmail.com", "outlook.com", "hotmail.com", "yahoo.com", "aol.com",
    "icloud.com", "protonmail.com", "zoho.com", "mail.com",
}

# Mail host names kept for callers that import them. MX records are not read
# here, so no check in this module uses them.
HOSTED_PROVIDERS_MX = {
    "google", "outlook", "microsoft", "proofpoint", "mimecast",
    "barracuda", "forcepoint",
}


def _split_email(value) -> tuple[str, str]:
    """(local part, domain) in lower case, or ("", "") when the cell is not an email."""
    email = cols.text(value).lower()
    if "@" not in email:
        return "", ""
    local, domain = email.rsplit("@", 1)
    return local, domain


def detect_catch_all(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Flag domains whose addresses look machine made (a hint, not a check).

    Works from the local parts seen per domain in this list. No SMTP or DNS
    lookup is made. Domains with fewer than two addresses are "unknown".
    """
    df = df.copy()

    email_col = cols.primary_email_column(df)
    if not email_col:
        return df, {"error": "No email column found"}

    parts = [_split_email(value) for value in df[email_col]]

    # Local parts seen per domain, in one pass
    by_domain: dict[str, list[str]] = {}
    for local, domain in parts:
        if domain and domain not in MAJOR_PROVIDERS:
            by_domain.setdefault(domain, []).append(local)

    domain_stats = {
        domain: _analyze_domain_pattern(local_parts, domain)
        for domain, local_parts in by_domain.items()
        if len(local_parts) >= 2
    }

    # Apply predictions
    predictions = []
    confidences = []
    reasons = []

    for _, domain in parts:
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
            reasons.append("Insufficient data" if domain else "No email")

    df["catch_all_prediction"] = predictions
    df["catch_all_confidence"] = confidences
    df["catch_all_reason"] = reasons

    pred_counts = {str(k): int(v) for k, v in pd.Series(predictions, dtype=object).value_counts().items()}

    report = {
        "total_analyzed": len(df),
        "domains_analyzed": len(domain_stats),
        "prediction_distribution": pred_counts,
        "likely_catch_all_domains": [
            d for d, s in domain_stats.items() if s["prediction"] == "likely_catch_all"
        ],
        "method": "pattern_heuristic",
        "note": METHOD_NOTE,
    }

    return df, report


def _analyze_domain_pattern(local_parts: list[str], domain: str) -> dict:
    """Score one domain from the local parts seen for it.

    Points are tenths. Random-looking or non-name local parts are the
    signals. "All different" and "few records" only add weight once a signal
    is present: on their own they describe every normal company.
    """
    total = len(local_parts)

    points = 0
    reasons = []

    # Check for random/hash-like local parts
    random_count = sum(1 for lp in local_parts if _looks_random(lp))
    random_ratio = random_count / total if total > 0 else 0

    if random_ratio > 0.5:
        points += 3
        reasons.append(f"{random_ratio:.0%} random-looking local parts")

    # Check for non-name patterns
    non_name = sum(1 for lp in local_parts if not _looks_like_name(lp))
    non_name_ratio = non_name / total if total > 0 else 0
    if non_name_ratio > 0.7:
        points += 2
        reasons.append(f"{non_name_ratio:.0%} non-name patterns")

    if points > 0:
        # Supporting detail only
        unique_ratio = len(set(local_parts)) / total if total > 0 else 0
        if unique_ratio == 1.0 and total > 3:
            points += 2
            reasons.append("All unique local parts")

        if total < 5:
            points += 1
            reasons.append("Small domain (few records)")

    score = points / 10

    # Determine prediction
    if points >= 5:
        return {
            "prediction": "likely_catch_all",
            "confidence": min(score, 0.85),
            "reason": "; ".join(reasons),
        }
    elif points >= 3:
        return {
            "prediction": "possibly_catch_all",
            "confidence": score,
            "reason": "; ".join(reasons),
        }
    else:
        return {
            "prediction": "not_catch_all",
            "confidence": round(1.0 - score, 2),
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
