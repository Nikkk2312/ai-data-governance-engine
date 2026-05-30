"""Data standardization and normalization transforms."""

from __future__ import annotations

import re
from urllib.parse import urlparse

import pandas as pd

# Default company suffixes to strip for matching
DEFAULT_SUFFIXES = [
    "inc", "inc.", "llc", "ltd", "ltd.", "corp", "corp.",
    "co", "co.", "plc", "gmbh", "ag", "sa", "pty", "limited",
]


def normalize_email(email: str | None) -> str | None:
    """Lowercase, trim, remove plus-tags from email addresses."""
    if not email or not isinstance(email, str):
        return None
    email = email.strip().lower()
    if "@" not in email:
        return email  # Invalid, but pass through for validation layer

    local, domain = email.rsplit("@", 1)
    # Remove plus-tag (user+tag@domain → user@domain)
    local = local.split("+")[0]
    return f"{local}@{domain}"


def canonicalize_domain(url: str | None) -> str | None:
    """Extract clean domain: strip protocol, www, path, UTMs."""
    if not url or not isinstance(url, str):
        return None
    url = url.strip().lower()

    # Add scheme if missing so urlparse works
    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    try:
        parsed = urlparse(url)
        domain = parsed.netloc or parsed.path.split("/")[0]
    except Exception:
        return url.strip().lower()

    # Strip www prefix
    if domain.startswith("www."):
        domain = domain[4:]

    # Remove port if present
    domain = domain.split(":")[0]

    return domain or None


def clean_company_name(name: str | None, suffixes: list[str] | None = None) -> str | None:
    """Strip legal suffixes and normalize for matching."""
    if not name or not isinstance(name, str):
        return None

    suffixes = suffixes or DEFAULT_SUFFIXES
    cleaned = name.strip()

    # Remove only the last trailing legal suffix (don't loop — "Corp" is a valid word)
    lower = cleaned.lower()
    for suffix in sorted(suffixes, key=len, reverse=True):
        patterns = [
            f", {suffix}$",
            f",{suffix}$",
            f" {suffix}$",
        ]
        for pattern in patterns:
            if re.search(pattern, lower):
                cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE).strip()
                cleaned = cleaned.rstrip(",.")
                return cleaned.strip()

    # Remove trailing commas/periods
    cleaned = cleaned.rstrip(",.")
    return cleaned.strip()


def proper_case_name(name: str | None) -> str | None:
    """Fix ALL CAPS or all-lowercase names to proper case."""
    if not name or not isinstance(name, str):
        return None
    name = name.strip()
    if name.isupper() or name.islower():
        return name.title()
    return name


def normalize_dataframe(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Apply all normalization transforms to a DataFrame based on config."""
    df = df.copy()

    # Email normalization
    email_cols = [c for c in df.columns if "email" in c.lower()]
    for col in email_cols:
        df[f"{col}_normalized"] = df[col].apply(normalize_email)

    # Domain canonicalization
    domain_cols = [c for c in df.columns if any(k in c.lower() for k in ["domain", "website", "url"])]
    for col in domain_cols:
        df[f"{col}_canonical"] = df[col].apply(canonicalize_domain)

    # If no explicit domain column, derive from email
    if not domain_cols and email_cols:
        primary_email = email_cols[0]
        df["domain_canonical"] = df[f"{primary_email}_normalized"].apply(
            lambda e: e.split("@")[1] if e and "@" in e else None
        )

    # Company name cleaning
    company_cols = [c for c in df.columns if any(k in c.lower() for k in ["company", "organization", "org"])]
    suffixes = config.get("normalization", {}).get("company_name", {}).get("remove_suffixes", DEFAULT_SUFFIXES)
    for col in company_cols:
        df[f"{col}_clean"] = df[col].apply(lambda x: clean_company_name(x, suffixes))

    # Name proper-casing
    name_cols = [c for c in df.columns if any(k in c.lower() for k in ["first_name", "last_name", "name"])]
    norm_cfg = config.get("normalization", {}).get("names", {})
    if norm_cfg.get("proper_case", True):
        for col in name_cols:
            if col not in email_cols:  # Don't case-fix email columns
                df[col] = df[col].apply(proper_case_name)

    return df
