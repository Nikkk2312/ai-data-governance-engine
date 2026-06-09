"""Field transformation engine — split, concat, format, derive fields."""

from __future__ import annotations

import re
from urllib.parse import urlparse

import pandas as pd


def split_full_name(df: pd.DataFrame, name_col: str = "full_name") -> pd.DataFrame:
    """Split a full name column into first_name and last_name."""
    df = df.copy()
    if name_col not in df.columns:
        return df

    def _split(name):
        if not name or not isinstance(name, str):
            return None, None
        parts = name.strip().split()
        if len(parts) == 1:
            return parts[0], None
        elif len(parts) == 2:
            return parts[0], parts[1]
        else:
            return parts[0], " ".join(parts[1:])

    splits = df[name_col].apply(lambda x: pd.Series(_split(x), index=["first_name", "last_name"]))
    if "first_name" not in df.columns:
        df["first_name"] = splits["first_name"]
    if "last_name" not in df.columns:
        df["last_name"] = splits["last_name"]

    return df


def concat_name(df: pd.DataFrame, first_col: str = "first_name", last_col: str = "last_name") -> pd.DataFrame:
    """Concatenate first and last name into full_name."""
    df = df.copy()
    if first_col in df.columns and last_col in df.columns:
        df["full_name"] = df.apply(
            lambda r: f"{r[first_col]} {r[last_col]}".strip()
            if pd.notna(r[first_col]) or pd.notna(r[last_col])
            else None,
            axis=1
        )
    return df


def normalize_linkedin_url(url: str | None) -> str | None:
    """Normalize LinkedIn profile URLs to canonical form."""
    if not url or not isinstance(url, str):
        return None

    url = url.strip().lower()

    # Extract the profile slug
    patterns = [
        r"linkedin\.com/in/([a-z0-9\-]+)",
        r"linkedin\.com/pub/([a-z0-9\-]+)",
    ]

    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            slug = match.group(1).rstrip("/")
            return f"https://www.linkedin.com/in/{slug}"

    # Company pages
    company_match = re.search(r"linkedin\.com/company/([a-z0-9\-]+)", url)
    if company_match:
        slug = company_match.group(1).rstrip("/")
        return f"https://www.linkedin.com/company/{slug}"

    return url


def normalize_linkedin_column(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize all LinkedIn URL columns in a DataFrame."""
    df = df.copy()
    linkedin_cols = [c for c in df.columns if "linkedin" in c.lower()]
    for col in linkedin_cols:
        df[f"{col}_normalized"] = df[col].apply(normalize_linkedin_url)
    return df


def detect_email_pattern(df: pd.DataFrame, email_col: str = "email_normalized") -> pd.DataFrame:
    """Detect email naming patterns per domain (first.last@, flast@, etc.)."""
    df = df.copy()
    if email_col not in df.columns:
        return df

    # Group by domain and detect pattern
    patterns_found = {}

    first_col = None
    last_col = None
    for col in df.columns:
        if col.lower() in ("first_name", "firstname"):
            first_col = col
        if col.lower() in ("last_name", "lastname"):
            last_col = col

    if not first_col or not last_col:
        df["email_pattern"] = None
        return df

    for idx, row in df.iterrows():
        email = row.get(email_col)
        first = row.get(first_col)
        last = row.get(last_col)

        if not email or not first or not last or "@" not in str(email):
            continue

        email = str(email).lower()
        first = str(first).lower().strip()
        last = str(last).lower().strip()
        local = email.split("@")[0]
        domain = email.split("@")[1]

        pattern = None
        if local == f"{first}.{last}":
            pattern = "first.last"
        elif local == f"{first}{last}":
            pattern = "firstlast"
        elif local == f"{first[0]}{last}":
            pattern = "flast"
        elif local == f"{first}{last[0]}":
            pattern = "firstl"
        elif local == f"{first[0]}.{last}":
            pattern = "f.last"
        elif local == f"{last}.{first}":
            pattern = "last.first"
        elif local == f"{first}":
            pattern = "first"
        elif local == f"{last}":
            pattern = "last"
        elif local == f"{first}_{last}":
            pattern = "first_last"
        elif local == f"{first}-{last}":
            pattern = "first-last"

        if pattern:
            if domain not in patterns_found:
                patterns_found[domain] = {}
            patterns_found[domain][pattern] = patterns_found[domain].get(pattern, 0) + 1

    # Determine dominant pattern per domain
    domain_patterns = {}
    for domain, pats in patterns_found.items():
        if pats:
            dominant = max(pats, key=pats.get)
            domain_patterns[domain] = dominant

    # Apply pattern to df
    df["email_pattern"] = df[email_col].apply(
        lambda e: domain_patterns.get(str(e).split("@")[1], None) if pd.notna(e) and "@" in str(e) else None
    )

    return df


def detect_timezone_from_country(country: str | None) -> str | None:
    """Estimate primary timezone from country name."""
    if not country or not isinstance(country, str):
        return None

    COUNTRY_TIMEZONES = {
        "united states": "America/New_York",
        "canada": "America/Toronto",
        "united kingdom": "Europe/London",
        "germany": "Europe/Berlin",
        "france": "Europe/Paris",
        "spain": "Europe/Madrid",
        "italy": "Europe/Rome",
        "netherlands": "Europe/Amsterdam",
        "australia": "Australia/Sydney",
        "japan": "Asia/Tokyo",
        "china": "Asia/Shanghai",
        "india": "Asia/Kolkata",
        "singapore": "Asia/Singapore",
        "brazil": "America/Sao_Paulo",
        "mexico": "America/Mexico_City",
        "south korea": "Asia/Seoul",
        "israel": "Asia/Jerusalem",
        "united arab emirates": "Asia/Dubai",
        "sweden": "Europe/Stockholm",
        "norway": "Europe/Oslo",
        "denmark": "Europe/Copenhagen",
        "finland": "Europe/Helsinki",
        "ireland": "Europe/Dublin",
        "switzerland": "Europe/Zurich",
        "austria": "Europe/Vienna",
        "belgium": "Europe/Brussels",
        "portugal": "Europe/Lisbon",
        "poland": "Europe/Warsaw",
        "new zealand": "Pacific/Auckland",
        "south africa": "Africa/Johannesburg",
        "argentina": "America/Buenos_Aires",
        "colombia": "America/Bogota",
        "chile": "America/Santiago",
        "turkey": "Europe/Istanbul",
        "russia": "Europe/Moscow",
        "hong kong": "Asia/Hong_Kong",
        "taiwan": "Asia/Taipei",
        "malaysia": "Asia/Kuala_Lumpur",
        "thailand": "Asia/Bangkok",
        "indonesia": "Asia/Jakarta",
        "philippines": "Asia/Manila",
        "vietnam": "Asia/Ho_Chi_Minh",
    }

    return COUNTRY_TIMEZONES.get(country.lower().strip())


def add_timezone_column(df: pd.DataFrame) -> pd.DataFrame:
    """Add timezone column based on country."""
    df = df.copy()
    country_col = None
    for col in df.columns:
        if col.lower() in ("country", "country_name"):
            country_col = col
            break

    if country_col:
        df["timezone"] = df[country_col].apply(detect_timezone_from_country)

    return df


def state_abbreviation(state: str | None) -> str | None:
    """Convert full state name to abbreviation (US states)."""
    if not state or not isinstance(state, str):
        return None

    US_STATES = {
        "alabama": "AL", "alaska": "AK", "arizona": "AZ", "arkansas": "AR",
        "california": "CA", "colorado": "CO", "connecticut": "CT", "delaware": "DE",
        "florida": "FL", "georgia": "GA", "hawaii": "HI", "idaho": "ID",
        "illinois": "IL", "indiana": "IN", "iowa": "IA", "kansas": "KS",
        "kentucky": "KY", "louisiana": "LA", "maine": "ME", "maryland": "MD",
        "massachusetts": "MA", "michigan": "MI", "minnesota": "MN", "mississippi": "MS",
        "missouri": "MO", "montana": "MT", "nebraska": "NE", "nevada": "NV",
        "new hampshire": "NH", "new jersey": "NJ", "new mexico": "NM", "new york": "NY",
        "north carolina": "NC", "north dakota": "ND", "ohio": "OH", "oklahoma": "OK",
        "oregon": "OR", "pennsylvania": "PA", "rhode island": "RI", "south carolina": "SC",
        "south dakota": "SD", "tennessee": "TN", "texas": "TX", "utah": "UT",
        "vermont": "VT", "virginia": "VA", "washington": "WA", "west virginia": "WV",
        "wisconsin": "WI", "wyoming": "WY", "district of columbia": "DC",
    }

    state = state.strip()
    if len(state) == 2 and state.upper() in US_STATES.values():
        return state.upper()
    return US_STATES.get(state.lower(), state)


def normalize_state_column(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize state/province columns to abbreviations."""
    df = df.copy()
    state_cols = [c for c in df.columns if c.lower() in ("state", "province", "state_province", "region")]
    for col in state_cols:
        df[col] = df[col].apply(state_abbreviation)
    return df


def revenue_estimate_from_employees(employee_count: int | None, industry: str | None = None) -> dict:
    """Estimate company revenue from employee count and industry."""
    if not employee_count:
        return {"estimated_revenue": None, "confidence": "none"}

    try:
        count = int(employee_count)
    except (ValueError, TypeError):
        return {"estimated_revenue": None, "confidence": "none"}

    # Industry-specific revenue-per-employee multipliers
    INDUSTRY_MULTIPLIERS = {
        "technology": 250000,
        "saas": 280000,
        "software": 270000,
        "fintech": 300000,
        "finance": 350000,
        "healthcare": 200000,
        "manufacturing": 180000,
        "retail": 150000,
        "consulting": 200000,
        "media": 220000,
        "education": 120000,
    }

    multiplier = 200000  # Default
    confidence = "low"

    if industry:
        industry_lower = industry.lower()
        for key, mult in INDUSTRY_MULTIPLIERS.items():
            if key in industry_lower:
                multiplier = mult
                confidence = "medium"
                break

    revenue = count * multiplier
    return {
        "estimated_revenue": revenue,
        "estimated_revenue_range": f"${revenue//1000000}M-${revenue*2//1000000}M",
        "confidence": confidence,
        "method": "employee_count_multiplier",
    }
