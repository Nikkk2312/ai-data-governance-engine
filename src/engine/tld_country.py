"""TLD-to-country mapping — populate country from email domain TLD."""

from __future__ import annotations

import pandas as pd


# Country-code TLDs to ISO country codes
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
    ".co": "CO", ".cl": "CL", ".pe": "PE", ".ve": "VE",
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
    "US": "North America", "CA": "North America", "MX": "North America",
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


def country_from_tld(email_or_domain: str) -> dict | None:
    """Extract country info from an email address or domain TLD."""
    if not email_or_domain or not isinstance(email_or_domain, str):
        return None

    # Extract domain
    domain = email_or_domain.strip().lower()
    if "@" in domain:
        domain = domain.split("@")[-1]

    # Skip generic TLDs
    generic_tlds = {".com", ".org", ".net", ".io", ".ai", ".co", ".app", ".dev", ".tech"}

    # Try multi-part TLDs first (e.g., .co.uk, .com.au)
    for tld, country_code in sorted(TLD_TO_COUNTRY.items(), key=lambda x: -len(x[0])):
        if domain.endswith(tld):
            return {
                "country_code": country_code,
                "country_name": COUNTRY_CODE_TO_NAME.get(country_code, country_code),
                "region": COUNTRY_TO_REGION.get(country_code, "Unknown"),
                "source": f"tld:{tld}",
                "confidence": 0.85,
            }

    return None


def populate_country_from_email(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Add country information derived from email domain TLDs."""
    df = df.copy()

    # Find email or domain column
    email_col = None
    for col in df.columns:
        if "email" in col.lower():
            email_col = col
            break
    if not email_col:
        for col in df.columns:
            if "domain" in col.lower():
                email_col = col
                break

    if not email_col:
        return df, {"error": "No email or domain column found"}

    # Find country column (or create one)
    country_col = None
    for col in df.columns:
        if "country" in col.lower():
            country_col = col
            break

    filled_count = 0

    results = df[email_col].apply(country_from_tld)

    if country_col:
        # Only fill where country is missing
        for idx, result in results.items():
            if result and (pd.isna(df.at[idx, country_col]) or str(df.at[idx, country_col]).strip() == ""):
                df.at[idx, country_col] = result["country_code"]
                filled_count += 1
    else:
        # Create new columns
        df["country_from_tld"] = results.apply(lambda x: x["country_code"] if x else None)
        df["country_name_from_tld"] = results.apply(lambda x: x["country_name"] if x else None)
        df["region_from_tld"] = results.apply(lambda x: x["region"] if x else None)
        filled_count = int(df["country_from_tld"].notna().sum())

    report = {
        "email_column_used": email_col,
        "records_enriched": filled_count,
        "total_records": len(df),
        "fill_rate": round(filled_count / len(df), 3) if len(df) > 0 else 0,
    }

    return df, report
