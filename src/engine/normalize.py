"""Data standardization and normalization transforms."""

from __future__ import annotations

import re
from urllib.parse import urlparse

import pandas as pd

try:
    import pycountry
    HAS_PYCOUNTRY = True
except ImportError:
    HAS_PYCOUNTRY = False

# Default company suffixes to strip for matching
DEFAULT_SUFFIXES = [
    "inc", "inc.", "llc", "ltd", "ltd.", "corp", "corp.",
    "co", "co.", "plc", "gmbh", "ag", "sa", "pty", "limited",
]

# TLD to country mapping for auto-populating country from email
TLD_COUNTRY_MAP = {
    "uk": "United Kingdom", "de": "Germany", "fr": "France", "it": "Italy",
    "es": "Spain", "nl": "Netherlands", "be": "Belgium", "pt": "Portugal",
    "at": "Austria", "ch": "Switzerland", "se": "Sweden", "dk": "Denmark",
    "no": "Norway", "fi": "Finland", "ie": "Ireland", "pl": "Poland",
    "cz": "Czech Republic", "hu": "Hungary", "ro": "Romania", "bg": "Bulgaria",
    "hr": "Croatia", "gr": "Greece", "ca": "Canada", "au": "Australia",
    "nz": "New Zealand", "jp": "Japan", "kr": "South Korea", "cn": "China",
    "in": "India", "br": "Brazil", "mx": "Mexico", "za": "South Africa",
    "ru": "Russia", "sg": "Singapore", "hk": "Hong Kong", "tw": "Taiwan",
    "il": "Israel", "ae": "United Arab Emirates", "sa": "Saudi Arabia",
    "ar": "Argentina", "cl": "Chile", "co": "Colombia", "my": "Malaysia",
    "th": "Thailand", "ph": "Philippines", "id": "Indonesia", "vn": "Vietnam",
    "tr": "Turkey", "ng": "Nigeria", "ke": "Kenya", "eg": "Egypt",
}

# Common country name aliases to standardized form
COUNTRY_ALIASES = {
    "usa": "United States", "us": "United States", "u.s.": "United States",
    "u.s.a.": "United States", "united states of america": "United States",
    "uk": "United Kingdom", "u.k.": "United Kingdom", "great britain": "United Kingdom",
    "england": "United Kingdom", "gb": "United Kingdom",
    "uae": "United Arab Emirates", "deutschland": "Germany",
    "espana": "Spain", "brasil": "Brazil", "italia": "Italy",
    "nederland": "Netherlands", "holland": "Netherlands",
    "schweiz": "Switzerland", "suisse": "Switzerland",
    "prc": "China", "rok": "South Korea", "rsa": "South Africa",
}

# Job title standardization patterns
TITLE_ABBREVIATIONS = {
    r"\bvp\b": "Vice President",
    r"\bsvp\b": "Senior Vice President",
    r"\bevp\b": "Executive Vice President",
    r"\bavp\b": "Assistant Vice President",
    r"\bsr\.?\b": "Senior",
    r"\bjr\.?\b": "Junior",
    r"\bmgr\.?\b": "Manager",
    r"\bdir\.?\b": "Director",
    r"\beng\.?\b": "Engineer",
    r"\bdev\.?\b": "Developer",
    r"\badmin\.?\b": "Administrator",
    r"\bcoord\.?\b": "Coordinator",
    r"\bexec\.?\b": "Executive",
    r"\basst\.?\b": "Assistant",
    r"\bassoc\.?\b": "Associate",
}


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


def normalize_country(country: str | None) -> str | None:
    """Standardize country names using aliases and pycountry."""
    if not country or not isinstance(country, str):
        return None
    country = country.strip()
    lower = country.lower()

    # Check aliases first
    if lower in COUNTRY_ALIASES:
        return COUNTRY_ALIASES[lower]

    # Try pycountry lookup
    if HAS_PYCOUNTRY:
        # Try by name
        try:
            c = pycountry.countries.lookup(country)
            return c.name
        except LookupError:
            pass
        # Try by alpha-2 / alpha-3
        try:
            c = pycountry.countries.get(alpha_2=country.upper())
            if c:
                return c.name
        except (LookupError, AttributeError):
            pass
        try:
            c = pycountry.countries.get(alpha_3=country.upper())
            if c:
                return c.name
        except (LookupError, AttributeError):
            pass

    # Return title-cased original if nothing matched
    if country.isupper() or country.islower():
        return country.title()
    return country


def normalize_job_title(title: str | None) -> str | None:
    """Expand abbreviations and standardize job titles."""
    if not title or not isinstance(title, str):
        return None
    title = title.strip()

    # Expand abbreviations
    result = title
    for pattern, replacement in TITLE_ABBREVIATIONS.items():
        result = re.sub(pattern, replacement, result, flags=re.IGNORECASE)

    # Fix ALL CAPS titles
    if result.isupper():
        result = result.title()

    return result.strip()


def country_from_email_tld(email: str | None) -> str | None:
    """Infer country from email domain TLD."""
    if not email or not isinstance(email, str) or "@" not in email:
        return None
    domain = email.split("@")[1].lower()
    tld = domain.split(".")[-1]
    return TLD_COUNTRY_MAP.get(tld)


def strip_whitespace_all(df: pd.DataFrame) -> pd.DataFrame:
    """Strip leading/trailing whitespace from all string columns."""
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].apply(lambda x: x.strip() if isinstance(x, str) else x)
    return df


def normalize_dataframe(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Apply all normalization transforms to a DataFrame based on config."""
    df = df.copy()

    # Strip whitespace from all string columns first
    df = strip_whitespace_all(df)

    # Email normalization (skip already-normalized columns)
    email_cols = [c for c in df.columns if "email" in c.lower()
                  and not c.endswith("_normalized") and not c.endswith("_status")]
    for col in email_cols:
        target = f"{col}_normalized"
        if target not in df.columns:
            df[target] = df[col].apply(normalize_email)

    # Domain canonicalization (skip already-canonicalized columns)
    domain_cols = [c for c in df.columns if any(k in c.lower() for k in ["domain", "website", "url"])
                   and not c.endswith("_canonical")]
    for col in domain_cols:
        target = f"{col}_canonical"
        if target not in df.columns:
            df[target] = df[col].apply(canonicalize_domain)

    # If no explicit domain column, derive from email
    if not domain_cols and email_cols:
        primary_email = email_cols[0]
        df["domain_canonical"] = df[f"{primary_email}_normalized"].apply(
            lambda e: e.split("@")[1] if e and "@" in e else None
        )

    # Company name cleaning (skip already-cleaned columns)
    company_cols = [c for c in df.columns if any(k in c.lower() for k in ["company", "organization", "org"])
                    and not c.endswith("_clean")]
    suffixes = config.get("normalization", {}).get("company_name", {}).get("remove_suffixes", DEFAULT_SUFFIXES)
    for col in company_cols:
        target = f"{col}_clean"
        if target not in df.columns:
            df[target] = df[col].apply(lambda x: clean_company_name(x, suffixes))

    # Name proper-casing
    name_cols = [c for c in df.columns if any(k in c.lower() for k in ["first_name", "last_name", "name"])]
    norm_cfg = config.get("normalization", {}).get("names", {})
    if norm_cfg.get("proper_case", True):
        for col in name_cols:
            if col not in email_cols:  # Don't case-fix email columns
                df[col] = df[col].apply(proper_case_name)

    # Country normalization
    country_cols = [c for c in df.columns if c.lower() in ("country", "country_name", "nation")]
    for col in country_cols:
        df[col] = df[col].apply(normalize_country)

    # Infer country from email TLD if no country column or has nulls
    if email_cols:
        primary_email_norm = f"{email_cols[0]}_normalized"
        if primary_email_norm in df.columns:
            if not country_cols:
                df["country_inferred"] = df[primary_email_norm].apply(country_from_email_tld)
            else:
                primary_country = country_cols[0]
                mask = df[primary_country].isna()
                if mask.any():
                    df.loc[mask, primary_country] = df.loc[mask, primary_email_norm].apply(country_from_email_tld)

    # Job title normalization (skip already-standardized columns)
    title_cols = [c for c in df.columns if any(k in c.lower() for k in ["title", "job_title", "position"])
                  and not c.endswith("_standardized") and not c.endswith("_seniority")
                  and not c.endswith("_department")]
    for col in title_cols:
        target = f"{col}_standardized"
        if target not in df.columns:
            df[target] = df[col].apply(normalize_job_title)

    return df
