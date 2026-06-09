"""Spam trap detection — identify pristine, recycled, and typo trap emails."""

from __future__ import annotations

import re

import pandas as pd


# Known spam trap patterns and indicators
KNOWN_TRAP_DOMAINS = {
    "spamcop.net", "abuse.net", "lashback.com", "spamhaus.org",
    "anti-spam.org", "spam-trap.com", "emailhygiene.com",
}

ROLE_ADDRESSES_HIGH_RISK = {
    "abuse", "postmaster", "spam", "noreply", "no-reply",
    "mailer-daemon", "null", "devnull", "blackhole",
}

ROLE_ADDRESSES_MEDIUM_RISK = {
    "admin", "administrator", "webmaster", "hostmaster", "info",
    "support", "sales", "marketing", "contact", "hello",
    "office", "team", "help", "billing", "security",
}

# Common typo domains (likely typo traps)
TYPO_DOMAINS = {
    "gmial.com": "gmail.com", "gmal.com": "gmail.com", "gamil.com": "gmail.com",
    "gmaill.com": "gmail.com", "gmali.com": "gmail.com", "gmail.co": "gmail.com",
    "yaho.com": "yahoo.com", "yahooo.com": "yahoo.com", "yhaoo.com": "yahoo.com",
    "hotmal.com": "hotmail.com", "hotmai.com": "hotmail.com", "hotmial.com": "hotmail.com",
    "outloo.com": "outlook.com", "outlok.com": "outlook.com",
    "aol.co": "aol.com", "aoll.com": "aol.com",
}

# Patterns indicating generated/trap emails
TRAP_PATTERNS = [
    r"^[a-z]{20,}@",           # Very long random local parts
    r"^\d{10,}@",              # All-numeric local parts
    r"^test\d+@",              # Test accounts
    r"^(spam|trap|honey|bait|seed)\d*@",  # Explicit trap names
    r"^[a-z]\d{8,}@",         # Single letter + many digits
    r"^[a-f0-9]{32}@",        # MD5-like hash local parts
]


def detect_spam_traps(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Detect potential spam trap emails in a DataFrame.

    Adds columns: spam_trap_risk, spam_trap_type, spam_trap_note
    """
    df = df.copy()

    # Find email column
    email_col = None
    for col in df.columns:
        if "email" in col.lower():
            email_col = col
            break

    if not email_col:
        return df, {"error": "No email column found"}

    risks = []
    types = []
    notes = []

    for _, row in df.iterrows():
        email = str(row.get(email_col, "")).lower().strip()
        risk, trap_type, note = _analyze_email(email)
        risks.append(risk)
        types.append(trap_type)
        notes.append(note)

    df["spam_trap_risk"] = risks
    df["spam_trap_type"] = types
    df["spam_trap_note"] = notes

    # Summary
    risk_counts = pd.Series(risks).value_counts().to_dict()
    type_counts = pd.Series(types).value_counts().to_dict()

    report = {
        "total_analyzed": len(df),
        "risk_distribution": risk_counts,
        "trap_types": {k: v for k, v in type_counts.items() if k != "none"},
        "high_risk_count": risk_counts.get("high", 0),
        "medium_risk_count": risk_counts.get("medium", 0),
        "clean_count": risk_counts.get("none", 0),
        "recommended_removes": risk_counts.get("high", 0),
        "recommended_reviews": risk_counts.get("medium", 0),
    }

    return df, report


def _analyze_email(email: str) -> tuple[str, str, str]:
    """Analyze a single email for spam trap indicators.

    Returns (risk_level, trap_type, note).
    """
    if not email or "@" not in email:
        return "none", "none", ""

    local, domain = email.rsplit("@", 1)

    # Check known trap domains
    if domain in KNOWN_TRAP_DOMAINS:
        return "high", "known_trap_domain", f"Known spam trap domain: {domain}"

    # Check typo domains
    if domain in TYPO_DOMAINS:
        return "high", "typo_trap", f"Likely typo trap (should be {TYPO_DOMAINS[domain]})"

    # Check high-risk role addresses
    if local in ROLE_ADDRESSES_HIGH_RISK:
        return "high", "role_address_trap", f"High-risk role address: {local}@"

    # Check trap patterns
    for pattern in TRAP_PATTERNS:
        if re.match(pattern, email):
            return "high", "pattern_trap", f"Matches trap pattern"

    # Check medium-risk role addresses
    if local in ROLE_ADDRESSES_MEDIUM_RISK:
        return "medium", "role_address", f"Role-based address: {local}@"

    # Check for suspicious patterns
    if len(local) > 30:
        return "medium", "suspicious_length", "Unusually long local part"

    # Check for all consonants (no vowels = likely generated)
    vowels = set("aeiou")
    if len(local) > 8 and not any(c in vowels for c in local if c.isalpha()):
        return "medium", "no_vowels", "No vowels in local part (likely generated)"

    # Check for excessive numbers
    digit_ratio = sum(1 for c in local if c.isdigit()) / len(local) if local else 0
    if digit_ratio > 0.7 and len(local) > 8:
        return "medium", "excessive_digits", "High digit ratio (possibly generated)"

    # Check for dead domains (very old TLDs that are recycled)
    if domain.endswith((".info", ".biz", ".xyz")) and len(local) > 15:
        return "low", "suspicious_tld", "Suspicious TLD + long local part"

    return "none", "none", ""


def filter_spam_traps(df: pd.DataFrame, remove_risk: str = "high") -> tuple[pd.DataFrame, dict]:
    """Remove identified spam traps from the dataset."""
    if "spam_trap_risk" not in df.columns:
        df, _ = detect_spam_traps(df)

    before = len(df)

    if remove_risk == "high":
        mask = df["spam_trap_risk"] != "high"
    elif remove_risk == "medium":
        mask = ~df["spam_trap_risk"].isin(["high", "medium"])
    else:
        mask = df["spam_trap_risk"] == "none"

    df_filtered = df[mask].copy()

    return df_filtered, {
        "before": before,
        "after": len(df_filtered),
        "removed": before - len(df_filtered),
        "removal_rate": round((before - len(df_filtered)) / before, 3) if before > 0 else 0,
    }
