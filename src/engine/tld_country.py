"""TLD-to-country mapping: fill in a country from the ending of an email domain.

Only country-code endings are used. Generic endings (".com", ".io", ".co" and
so on) say nothing about where a company is, so they give no country.
"""

from __future__ import annotations

import re
from functools import lru_cache

import pandas as pd
import pycountry

from engine.columns import country_columns, is_filled, primary_email_column, text, website_columns


# Country-code TLDs to ISO country codes.
# ".co" is not here on purpose: it is sold worldwide as a generic ending.
# Colombian sites that use the country form end in ".com.co".
TLD_TO_COUNTRY = {
    # Europe
    ".uk": "GB", ".co.uk": "GB", ".org.uk": "GB",
    ".de": "DE", ".fr": "FR", ".it": "IT", ".es": "ES",
    ".nl": "NL", ".be": "BE", ".at": "AT", ".ch": "CH",
    ".se": "SE", ".no": "NO", ".dk": "DK", ".fi": "FI",
    ".pl": "PL", ".cz": "CZ", ".pt": "PT", ".gr": "GR",
    ".ie": "IE", ".ro": "RO", ".hu": "HU", ".bg": "BG",
    ".hr": "HR", ".sk": "SK", ".si": "SI", ".lt": "LT",
    ".lv": "LV", ".ee": "EE", ".lu": "LU", ".mt": "MT",
    ".cy": "CY", ".is": "IS", ".ua": "UA", ".rs": "RS",
    # Americas
    ".ca": "CA", ".mx": "MX", ".br": "BR", ".ar": "AR",
    ".com.co": "CO", ".cl": "CL", ".pe": "PE", ".ve": "VE",
    ".ec": "EC", ".uy": "UY", ".py": "PY", ".bo": "BO",
    ".cr": "CR", ".pa": "PA", ".do": "DO", ".gt": "GT",
    ".us": "US",
    # Asia-Pacific
    ".jp": "JP", ".cn": "CN", ".kr": "KR", ".in": "IN",
    ".au": "AU", ".nz": "NZ", ".sg": "SG", ".hk": "HK",
    ".tw": "TW", ".th": "TH", ".my": "MY", ".id": "ID",
    ".ph": "PH", ".vn": "VN", ".pk": "PK", ".bd": "BD",
    ".lk": "LK", ".np": "NP",
    ".co.jp": "JP", ".co.kr": "KR", ".co.in": "IN",
    ".com.au": "AU", ".co.nz": "NZ", ".com.sg": "SG",
    ".com.hk": "HK", ".com.tw": "TW", ".co.th": "TH",
    ".com.my": "MY", ".co.id": "ID", ".com.ph": "PH",
    ".com.br": "BR", ".com.ar": "AR", ".com.mx": "MX",
    # Middle East & Africa
    ".il": "IL", ".ae": "AE", ".sa": "SA", ".qa": "QA",
    ".kw": "KW", ".bh": "BH", ".om": "OM", ".jo": "JO",
    ".lb": "LB", ".eg": "EG", ".za": "ZA", ".ng": "NG",
    ".ke": "KE", ".gh": "GH", ".tz": "TZ", ".ma": "MA",
    ".tn": "TN", ".tr": "TR",
    # Russia & CIS
    ".ru": "RU", ".by": "BY", ".kz": "KZ", ".uz": "UZ",
}

# Endings that are used worldwide and carry no country.
GENERIC_TLDS = {".com", ".org", ".net", ".io", ".ai", ".co", ".app", ".dev", ".tech",
                ".info", ".biz", ".xyz", ".example", ".test", ".invalid", ".localhost"}

# Longest ending first, so ".co.uk" is tried before ".uk". A generic ending is
# never used as a country, even if someone adds it to the table above.
_TLDS_BY_LENGTH = sorted(
    (item for item in TLD_TO_COUNTRY.items() if item[0] not in GENERIC_TLDS),
    key=lambda item: -len(item[0]),
)

# Country code to full name
COUNTRY_CODE_TO_NAME = {
    "US": "United States", "GB": "United Kingdom", "CA": "Canada",
    "DE": "Germany", "FR": "France", "IT": "Italy", "ES": "Spain",
    "NL": "Netherlands", "BE": "Belgium", "AT": "Austria", "CH": "Switzerland",
    "SE": "Sweden", "NO": "Norway", "DK": "Denmark", "FI": "Finland",
    "PL": "Poland", "CZ": "Czech Republic", "PT": "Portugal", "GR": "Greece",
    "IE": "Ireland", "RO": "Romania", "HU": "Hungary", "BG": "Bulgaria",
    "JP": "Japan", "CN": "China", "KR": "South Korea", "IN": "India",
    "AU": "Australia", "NZ": "New Zealand", "SG": "Singapore", "HK": "Hong Kong",
    "TW": "Taiwan", "TH": "Thailand", "MY": "Malaysia", "ID": "Indonesia",
    "BR": "Brazil", "AR": "Argentina", "MX": "Mexico", "CO": "Colombia",
    "CL": "Chile", "IL": "Israel", "AE": "UAE", "SA": "Saudi Arabia",
    "ZA": "South Africa", "NG": "Nigeria", "RU": "Russia", "TR": "Turkey",
    "UA": "Ukraine", "PH": "Philippines", "VN": "Vietnam",
}

# Region mapping
COUNTRY_TO_REGION = {
    "US": "North America", "CA": "North America",
    "GB": "Europe", "DE": "Europe", "FR": "Europe", "IT": "Europe",
    "ES": "Europe", "NL": "Europe", "BE": "Europe", "AT": "Europe",
    "CH": "Europe", "SE": "Europe", "NO": "Europe", "DK": "Europe",
    "FI": "Europe", "PL": "Europe", "CZ": "Europe", "PT": "Europe",
    "GR": "Europe", "IE": "Europe", "RO": "Europe", "HU": "Europe",
    "JP": "Asia-Pacific", "CN": "Asia-Pacific", "KR": "Asia-Pacific",
    "IN": "Asia-Pacific", "AU": "Asia-Pacific", "NZ": "Asia-Pacific",
    "SG": "Asia-Pacific", "HK": "Asia-Pacific", "TW": "Asia-Pacific",
    "BR": "Latin America", "AR": "Latin America", "CO": "Latin America",
    "CL": "Latin America", "MX": "Latin America",
    "IL": "Middle East", "AE": "Middle East", "SA": "Middle East",
    "ZA": "Africa", "NG": "Africa", "KE": "Africa",
    "RU": "Eastern Europe", "UA": "Eastern Europe", "TR": "Middle East",
}

# Where the table above holds an abbreviation, the full name to write into a column of names.
_FULL_NAMES = {"AE": "United Arab Emirates"}

# Everyday country names that the ISO list spells another way.
_COUNTRY_ALIASES = {
    "uk": "GB", "great britain": "GB", "britain": "GB", "england": "GB", "scotland": "GB",
    "wales": "GB", "northern ireland": "GB",
    "us": "US", "usa": "US", "america": "US", "united states of america": "US",
    "russia": "RU", "turkey": "TR", "south korea": "KR", "korea": "KR", "uae": "AE",
    "holland": "NL", "the netherlands": "NL", "czech republic": "CZ", "vietnam": "VN",
    "taiwan": "TW", "iran": "IR", "hong kong": "HK",
}


@lru_cache(maxsize=4096)
def _lookup_country(cleaned: str) -> str | None:
    if cleaned in _COUNTRY_ALIASES:
        return _COUNTRY_ALIASES[cleaned]
    try:
        return pycountry.countries.lookup(cleaned).alpha_2
    except LookupError:
        return None


def country_code(value) -> str | None:
    """The ISO two-letter code for a country given as a code or a name.

    "DE", "de", "DEU", "Germany" and "germany " all give "DE". An empty or
    unknown value gives None.
    """
    cleaned = re.sub(r"\s+", " ", text(value).lower().replace(".", "")).strip()
    if not cleaned:
        return None
    return _lookup_country(cleaned)


def country_name(code: str) -> str | None:
    """The everyday English name for an ISO two-letter code."""
    if not code:
        return None
    if code in _FULL_NAMES:
        return _FULL_NAMES[code]
    if code in COUNTRY_CODE_TO_NAME:
        return COUNTRY_CODE_TO_NAME[code]
    country = pycountry.countries.get(alpha_2=code)
    if country is None:
        return None
    return getattr(country, "common_name", None) or country.name


def _column_form(values) -> str:
    """How a country column is written: "alpha_2" (DE), "alpha_3" (DEU) or "name" (Germany)."""
    filled = [text(v) for v in values if is_filled(v)]
    if not filled:
        return "alpha_2"
    two = sum(1 for v in filled if len(v) == 2 and v.isalpha())
    three = sum(1 for v in filled if len(v) == 3 and v.isalpha() and v.isupper())
    if two >= len(filled) / 2:
        return "alpha_2"
    if three >= len(filled) / 2:
        return "alpha_3"
    return "name"


def _in_form(code: str, form: str) -> str:
    if form == "name":
        return country_name(code) or code
    if form == "alpha_3":
        country = pycountry.countries.get(alpha_2=code)
        return country.alpha_3 if country else code
    return code


def country_from_tld(email_or_domain: str) -> dict | None:
    """Extract country info from an email address or domain TLD.

    Returns None for generic endings such as ".com" or ".co".
    """
    if not email_or_domain or not isinstance(email_or_domain, str):
        return None

    # Extract domain
    domain = email_or_domain.strip().lower()
    if "@" in domain:
        domain = domain.split("@")[-1]
    domain = re.sub(r"^[a-z]+://", "", domain).split("/")[0].split(":")[0].strip(" .>")
    if "." not in domain:
        return None

    # Try multi-part TLDs first (e.g., .co.uk, .com.au)
    for tld, code in _TLDS_BY_LENGTH:
        if domain.endswith(tld):
            return {
                "country_code": code,
                "country_name": COUNTRY_CODE_TO_NAME.get(code, code),
                "region": COUNTRY_TO_REGION.get(code, "Unknown"),
                "source": f"tld:{tld}",
                "confidence": 0.85,
            }

    # Generic or unknown ending: no country can be read from it
    return None


def populate_country_from_email(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Add country information derived from email domain TLDs.

    Only empty country cells are filled, in the form the column already uses:
    names when it holds names, ISO codes when it holds codes.
    """
    df = df.copy()

    # Find email or domain column
    email_col = primary_email_column(df)
    if not email_col:
        domains = website_columns(df)
        email_col = domains[0] if domains else None

    if not email_col:
        return df, {"error": "No email or domain column found"}

    # Find country column (or create one)
    found = country_columns(df)
    country_col = found[0] if found else None

    filled_count = 0
    results = [country_from_tld(v) if isinstance(v, str) else None for v in df[email_col].tolist()]

    if country_col:
        existing = df[country_col].tolist()
        form = _column_form(existing)
        to_fill = [
            (position, _in_form(result["country_code"], form))
            for position, (result, current) in enumerate(zip(results, existing))
            if result and not is_filled(current)
        ]
        if to_fill:
            # An all-empty column is numeric: text cannot be written into it as it is
            if not (pd.api.types.is_object_dtype(df[country_col].dtype)
                    or pd.api.types.is_string_dtype(df[country_col].dtype)):
                df[country_col] = df[country_col].astype(object)
            col_position = df.columns.get_loc(country_col)
            for position, value in to_fill:
                df.iat[position, col_position] = value
        filled_count = len(to_fill)
    else:
        # Create new columns
        df["country_from_tld"] = pd.Series(
            [r["country_code"] if r else None for r in results], index=df.index, dtype=object)
        df["country_name_from_tld"] = pd.Series(
            [r["country_name"] if r else None for r in results], index=df.index, dtype=object)
        df["region_from_tld"] = pd.Series(
            [r["region"] if r else None for r in results], index=df.index, dtype=object)
        filled_count = int(df["country_from_tld"].notna().sum())

    report = {
        "email_column_used": email_col,
        "records_enriched": filled_count,
        "total_records": len(df),
        "fill_rate": round(filled_count / len(df), 3) if len(df) > 0 else 0,
    }
    if country_col:
        report["country_column_used"] = country_col

    return df, report
