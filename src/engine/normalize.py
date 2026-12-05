"""Data standardization and normalization transforms."""

from __future__ import annotations

import re
from urllib.parse import urlparse

import pandas as pd

from engine import columns as cols
from engine.title_standardization import standardize_title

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
    "ar": "Argentina", "cl": "Chile", "my": "Malaysia",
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
    "u.s": "United States", "america": "United States", "britain": "United Kingdom",
    "scotland": "United Kingdom", "wales": "United Kingdom", "northern ireland": "United Kingdom",
    "korea": "South Korea", "south korea": "South Korea", "north korea": "North Korea",
    "russia": "Russia", "turkey": "Turkey", "czech republic": "Czech Republic",
    "vietnam": "Vietnam", "the netherlands": "Netherlands", "iran": "Iran", "taiwan": "Taiwan",
    "ivory coast": "Ivory Coast", "macedonia": "North Macedonia",
}

# Everyday names for countries whose official ISO name reads oddly in a contact list
FRIENDLY_COUNTRY_NAMES = {
    "US": "United States", "GB": "United Kingdom", "KR": "South Korea", "KP": "North Korea",
    "RU": "Russia", "TR": "Turkey", "CZ": "Czech Republic", "VN": "Vietnam", "TW": "Taiwan",
    "IR": "Iran", "SY": "Syria", "LA": "Laos", "MD": "Moldova", "BO": "Bolivia",
    "VE": "Venezuela", "TZ": "Tanzania", "BN": "Brunei", "PS": "Palestine",
    "MK": "North Macedonia", "NL": "Netherlands", "CI": "Ivory Coast",
}

def normalize_email(email: str | None) -> str | None:
    """Lowercase, trim, remove plus-tags from email addresses."""
    if not email or not isinstance(email, str):
        return None
    email = email.strip().lower()
    if "@" not in email:
        return email  # Invalid, but pass through for validation layer

    local, domain = email.rsplit("@", 1)
    # Remove plus-tag (user+tag@domain becomes user@domain)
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
    domain = domain.split(":")[0].strip(".")

    # "n/a", "none" and other non-addresses are not domains
    if "." not in domain or " " in domain or "@" in domain:
        return None

    return domain or None


def clean_company_name(name: str | None, suffixes: list[str] | None = None) -> str | None:
    """Strip legal suffixes and normalize for matching."""
    if not name or not isinstance(name, str):
        return None

    suffixes = suffixes or DEFAULT_SUFFIXES
    cleaned = name.strip()

    # Remove only the last trailing legal suffix (do not loop: "Corp" is a valid word)
    lower = cleaned.lower()
    for suffix in sorted(suffixes, key=len, reverse=True):
        escaped = re.escape(suffix)  # "co." must not match "Cox"
        patterns = [
            f", {escaped}$",
            f",{escaped}$",
            f" {escaped}$",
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
    """Standardize country names: "US", "usa", "U.S.A." and "United States" become one spelling.

    A value that is not recognised is returned as it was (only its casing is
    fixed), never replaced with a guess.
    """
    if not country or not isinstance(country, str):
        return None
    country = country.strip()
    if not country:
        return None
    lower = country.lower().rstrip(".")

    # Check aliases first
    if lower in COUNTRY_ALIASES:
        return COUNTRY_ALIASES[lower]
    if country.lower() in COUNTRY_ALIASES:
        return COUNTRY_ALIASES[country.lower()]

    # ISO lookup: handles two and three letter codes, names and official names
    if HAS_PYCOUNTRY:
        try:
            match = pycountry.countries.lookup(country)
        except LookupError:
            match = None
        if match is not None:
            return (FRIENDLY_COUNTRY_NAMES.get(match.alpha_2)
                    or getattr(match, "common_name", None) or match.name)

    # Return title-cased original if nothing matched
    if country.isupper() or country.islower():
        return country.title()
    return country


def normalize_job_title(title: str | None) -> str | None:
    """Expand abbreviations and give a job title one canonical spelling."""
    if not title or not isinstance(title, str) or not title.strip():
        return None
    return standardize_title(title)["standardized"] or None


def country_from_email_tld(email: str | None) -> str | None:
    """Infer country from email domain TLD."""
    if not email or not isinstance(email, str) or "@" not in email:
        return None
    domain = email.split("@")[1].lower()
    tld = domain.split(".")[-1]
    return TLD_COUNTRY_MAP.get(tld)


def strip_whitespace_all(df: pd.DataFrame) -> pd.DataFrame:
    """Strip leading/trailing whitespace from all text columns. Cells left empty become missing."""
    for col in df.columns:
        if cols.is_text_column(df[col]):
            df[col] = df[col].map(
                lambda x: (x.strip() or None) if isinstance(x, str) else x
            )
    return df


def normalize_dataframe(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Apply all normalization transforms to a DataFrame based on config.

    Source columns are kept. Cleaned values go to new columns
    (``email_normalized``, ``website_canonical``, ``company_clean``,
    ``title_standardized``); only name casing and country spelling are fixed in
    place. Safe to run more than once.
    """
    config = config or {}
    df = df.copy()

    # Strip whitespace from all string columns first
    df = strip_whitespace_all(df)

    # Email normalization
    email_cols = cols.email_columns(df)
    for col in email_cols:
        df[f"{col}_normalized"] = df[col].map(normalize_email)

    # Domain canonicalization
    domain_cols = cols.website_columns(df)
    for col in domain_cols:
        df[f"{col}_canonical"] = df[col].map(canonicalize_domain)

    # If no explicit domain column, derive from email
    if not domain_cols and email_cols:
        primary_email = email_cols[0]
        df["domain_canonical"] = df[f"{primary_email}_normalized"].map(
            lambda e: e.split("@")[1] if isinstance(e, str) and "@" in e else None
        )

    # Company name cleaning
    suffixes = config.get("normalization", {}).get("company_name", {}).get("remove_suffixes", DEFAULT_SUFFIXES)
    for col in cols.company_columns(df):
        df[f"{col}_clean"] = df[col].map(lambda x: clean_company_name(x, suffixes))

    # Name proper-casing: people only, never company or file names
    norm_cfg = config.get("normalization", {}).get("names", {})
    if norm_cfg.get("proper_case", True):
        for col in cols.person_name_columns(df):
            df[col] = df[col].map(lambda x: proper_case_name(x) if isinstance(x, str) else x)

    # Country normalization
    country_cols = cols.country_columns(df)
    for col in country_cols:
        df[col] = df[col].map(lambda x: normalize_country(x) if isinstance(x, str) else x)

    # Infer country from the email's country-code ending, and say so, when it is missing
    infer = config.get("normalization", {}).get("country", {}).get("infer_from_email_tld", True)
    if email_cols and infer:
        primary_email_norm = f"{email_cols[0]}_normalized"
        inferred = df[primary_email_norm].map(country_from_email_tld)
        if not country_cols:
            if inferred.notna().any():
                df["country_inferred"] = inferred
        else:
            primary_country = country_cols[0]
            mask = ~df[primary_country].map(cols.is_filled) & inferred.notna()
            if mask.any():
                df[primary_country] = df[primary_country].astype(object)
                df.loc[mask, primary_country] = inferred[mask]
                source = df["country_source"].astype(object) if "country_source" in df.columns \
                    else pd.Series(None, index=df.index, dtype=object)
                source[mask] = "email_tld"
                df["country_source"] = source

    # Job title standardization
    title_col = cols.title_column(df)
    if title_col:
        df[f"{title_col}_standardized"] = df[title_col].map(
            lambda x: normalize_job_title(x) if isinstance(x, str) else None
        )

    return df
