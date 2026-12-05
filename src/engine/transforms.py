"""Field transformation engine: split, concat, format, derive fields."""

from __future__ import annotations

import re
from urllib.parse import unquote

import pandas as pd

from engine.columns import country_columns, is_derived, is_filled, text
from engine.tld_country import country_code


def split_full_name(df: pd.DataFrame, name_col: str = "full_name") -> pd.DataFrame:
    """Split a full name column into first_name and last_name."""
    df = df.copy()
    if name_col not in df.columns:
        return df

    def _split(name):
        parts = text(name).split() if isinstance(name, str) else []
        if not parts:
            return None, None
        if len(parts) == 1:
            return parts[0], None
        return parts[0], " ".join(parts[1:])

    splits = [_split(x) for x in df[name_col].tolist()]
    if "first_name" not in df.columns:
        df["first_name"] = pd.Series([s[0] for s in splits], index=df.index, dtype=object)
    if "last_name" not in df.columns:
        df["last_name"] = pd.Series([s[1] for s in splits], index=df.index, dtype=object)

    return df


def concat_name(df: pd.DataFrame, first_col: str = "first_name", last_col: str = "last_name") -> pd.DataFrame:
    """Concatenate first and last name into full_name.

    A missing part is left out ("Asha", not "Asha nan"). With both parts
    missing the full name stays empty.
    """
    df = df.copy()
    if first_col in df.columns and last_col in df.columns:
        names = [
            " ".join(part for part in (text(first), text(last)) if part) or None
            for first, last in zip(df[first_col].tolist(), df[last_col].tolist())
        ]
        df["full_name"] = pd.Series(names, index=df.index, dtype=object)
    return df


def normalize_linkedin_url(url: str | None) -> str | None:
    """Normalize LinkedIn profile URLs to canonical form."""
    if not url or not isinstance(url, str):
        return None

    # Percent-escapes are decoded first, so "jos%C3%A9" keeps its whole slug
    url = unquote(url.strip()).lower()

    # Extract the profile slug: everything up to the next "/", "?" or "#"
    patterns = [
        r"linkedin\.com/in/([^/?#\s]+)",
        r"linkedin\.com/pub/([^/?#\s]+)",
    ]

    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            slug = match.group(1).rstrip("/")
            return f"https://www.linkedin.com/in/{slug}"

    # Company pages
    company_match = re.search(r"linkedin\.com/company/([^/?#\s]+)", url)
    if company_match:
        slug = company_match.group(1).rstrip("/")
        return f"https://www.linkedin.com/company/{slug}"

    return url


def normalize_linkedin_column(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize all LinkedIn URL columns in a DataFrame.

    Writes ``<column>_normalized`` next to each source column. Columns this
    function made on an earlier run are skipped, so it is safe to run twice.
    """
    df = df.copy()
    linkedin_cols = [c for c in df.columns if "linkedin" in str(c).lower() and not is_derived(c)]
    for col in linkedin_cols:
        df[f"{col}_normalized"] = pd.Series(
            [normalize_linkedin_url(v) for v in df[col].tolist()], index=df.index, dtype=object)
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

    for email, first, last in zip(df[email_col].tolist(), df[first_col].tolist(), df[last_col].tolist()):
        # Missing or blank names cannot show a pattern (and have no first letter)
        email = text(email).lower()
        first = text(first).lower()
        last = text(last).lower()
        if not email or not first or not last or "@" not in email:
            continue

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
    df["email_pattern"] = pd.Series(
        [domain_patterns.get(text(e).lower().split("@")[1]) if "@" in text(e) else None
         for e in df[email_col].tolist()],
        index=df.index, dtype=object,
    )

    return df


def detect_timezone_from_country(country: str | None) -> str | None:
    """Estimate the main timezone of a country given as a name or an ISO code.

    "Germany", "germany", "DE" and "DEU" all give "Europe/Berlin". For a
    country with several timezones this is the one of its largest business hub.
    """
    if not country or not isinstance(country, str):
        return None

    direct = _COUNTRY_TIMEZONES.get(country.lower().strip())
    if direct:
        return direct
    return _TIMEZONE_BY_CODE.get(country_code(country))


def _build_timezone_tables() -> tuple[dict, dict]:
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

    by_code = {}
    for name, zone in COUNTRY_TIMEZONES.items():
        code = country_code(name)
        if code:
            by_code.setdefault(code, zone)
    return COUNTRY_TIMEZONES, by_code


# Timezone by country name (lower case) and by ISO two-letter code
_COUNTRY_TIMEZONES, _TIMEZONE_BY_CODE = _build_timezone_tables()


def add_timezone_column(df: pd.DataFrame) -> pd.DataFrame:
    """Add timezone column based on country (names and ISO codes both work)."""
    df = df.copy()
    found = country_columns(df)

    if found:
        df["timezone"] = pd.Series(
            [detect_timezone_from_country(v) for v in df[found[0]].tolist()], index=df.index, dtype=object)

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


def _money(amount: float) -> str:
    """A short money label: $400K, $1.5M, $10M, $2B."""
    for size, unit in ((1_000_000_000, "B"), (1_000_000, "M"), (1_000, "K")):
        if amount >= size:
            scaled = amount / size
            label = f"{scaled:.1f}".rstrip("0").rstrip(".") if scaled < 10 else f"{scaled:.0f}"
            return f"${label}{unit}"
    return f"${amount:.0f}"


def revenue_estimate_from_employees(employee_count: int | None, industry: str | None = None) -> dict:
    """Rough revenue guess: employee count times a fixed revenue-per-employee figure.

    The per-employee figures below are round numbers chosen by hand, not
    reported data, so treat the result as an order of magnitude only.
    """
    if not is_filled(employee_count):
        return {"estimated_revenue": None, "confidence": "none"}

    try:
        count = int(float(employee_count))
    except (ValueError, TypeError, OverflowError):
        return {"estimated_revenue": None, "confidence": "none"}
    if count <= 0:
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

    if is_filled(industry):
        industry_lower = text(industry).lower()
        for key, mult in INDUSTRY_MULTIPLIERS.items():
            if key in industry_lower:
                multiplier = mult
                confidence = "medium"
                break

    revenue = count * multiplier
    return {
        "estimated_revenue": revenue,
        "estimated_revenue_range": f"{_money(revenue)}-{_money(revenue * 2)}",
        "confidence": confidence,
        "method": "employee_count_multiplier",
        "note": "Rough guess from employee count and a fixed per-employee figure. Not reported revenue.",
    }
