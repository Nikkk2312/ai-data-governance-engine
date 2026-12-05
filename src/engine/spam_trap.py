"""Spam trap risk heuristics for email lists.

Flags typo domains, a short list of known trap domains, role mailboxes that
should not receive bulk mail, and addresses that look machine-made. Real
pristine and recycled traps are kept secret by the lists that run them, so no
offline check can identify them. A "high" result here means "do not mail this
address", not "this is a confirmed trap".
"""

from __future__ import annotations

import re

import pandas as pd

from engine.columns import primary_email_column, text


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

# Patterns that mark an address as made for testing or trapping. These are high risk.
# All-digit mailbox names and long letters-only names are NOT here: phone-number
# and numeric-id addresses are ordinary mailboxes at several large providers, and
# a full name easily runs past 20 letters.
TRAP_PATTERNS = [
    r"^test\d+@",              # Test accounts
    r"^(spam|trap|honey|bait|seed)\d*@",  # Explicit trap names
    r"^[a-f0-9]{32}@",        # MD5-like hash local parts
]

# Patterns that deserve a look but are common in real mailboxes (student and staff ids)
REVIEW_PATTERNS = [
    r"^[a-z]\d{8,}@",         # Single letter + many digits
]

# Risk levels each filter setting removes
_REMOVE_LEVELS = {
    "high": {"high"},
    "medium": {"high", "medium"},
    "low": {"high", "medium", "low"},
    "all": {"high", "medium", "low"},
    "any": {"high", "medium", "low"},
}


def detect_spam_traps(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Flag emails that carry spam trap risk signs.

    Adds columns: spam_trap_risk, spam_trap_type, spam_trap_note
    """
    df = df.copy()

    # Find the email column (never an engine column such as email_category)
    email_col = primary_email_column(df)

    if email_col is None:
        return df, {"error": "No email column found"}

    risks = []
    types = []
    notes = []

    for value in df[email_col].tolist():
        risk, trap_type, note = _analyze_email(text(value).lower())
        risks.append(risk)
        types.append(trap_type)
        notes.append(note)

    df["spam_trap_risk"] = pd.Series(risks, index=df.index, dtype=object)
    df["spam_trap_type"] = pd.Series(types, index=df.index, dtype=object)
    df["spam_trap_note"] = pd.Series(notes, index=df.index, dtype=object)

    # Summary
    risk_counts = {str(k): int(v) for k, v in pd.Series(risks, dtype=object).value_counts().items()}
    type_counts = {str(k): int(v) for k, v in pd.Series(types, dtype=object).value_counts().items()}

    report = {
        "total_analyzed": len(df),
        "email_column": email_col,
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
            return "high", "pattern_trap", "Matches trap pattern"

    # Check medium-risk role addresses
    if local in ROLE_ADDRESSES_MEDIUM_RISK:
        return "medium", "role_address", f"Role-based address: {local}@"

    for pattern in REVIEW_PATTERNS:
        if re.match(pattern, email):
            return "medium", "generated_pattern", "Letter plus a long number (possibly generated, often an id)"

    # Check for suspicious patterns
    if len(local) > 30:
        return "medium", "suspicious_length", "Unusually long local part"

    # An all-digit mailbox name is a phone number or account number. Common, not a trap sign.
    if local.isdigit():
        return "none", "none", ""

    # Check for all consonants (no vowels = likely generated)
    vowels = set("aeiou")
    if len(local) > 8 and any(c.isalpha() for c in local) and not any(c in vowels for c in local if c.isalpha()):
        return "medium", "no_vowels", "No vowels in local part (likely generated)"

    # Check for excessive numbers
    digit_ratio = sum(1 for c in local if c.isdigit()) / len(local) if local else 0
    if digit_ratio > 0.7 and len(local) > 8:
        return "medium", "excessive_digits", "High digit ratio (possibly generated)"

    # Check for low-cost TLDs with a long local part
    if domain.endswith((".info", ".biz", ".xyz")) and len(local) > 15:
        return "low", "suspicious_tld", "Suspicious TLD + long local part"

    return "none", "none", ""


def filter_spam_traps(df: pd.DataFrame, remove_risk: str = "high") -> tuple[pd.DataFrame, dict]:
    """Remove flagged addresses from the dataset.

    ``remove_risk``: "high" removes high risk rows, "medium" removes high and
    medium, "low" (or "all") removes every flagged row. An unknown level, or
    data without an email column, removes nothing and reports an error.
    """
    before = len(df)

    def unchanged(error: str) -> tuple[pd.DataFrame, dict]:
        return df.copy(), {"before": before, "after": before, "removed": 0, "removal_rate": 0, "error": error}

    levels = _REMOVE_LEVELS.get(text(remove_risk).lower())
    if levels is None:
        return unchanged(f"Unknown risk level '{remove_risk}'. Options: high, medium, low, all.")

    if "spam_trap_risk" not in df.columns:
        df, report = detect_spam_traps(df)
        if "error" in report:
            return unchanged(report["error"])

    df_filtered = df[~df["spam_trap_risk"].isin(levels)].copy()

    return df_filtered, {
        "before": before,
        "after": len(df_filtered),
        "removed": before - len(df_filtered),
        "removal_rate": round((before - len(df_filtered)) / before, 3) if before > 0 else 0,
    }
