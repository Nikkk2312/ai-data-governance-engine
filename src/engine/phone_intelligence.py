"""Phone intelligence — carrier detection, line type, activity scoring."""

from __future__ import annotations

import re

import pandas as pd


# Country code to country mapping
COUNTRY_CODES = {
    "1": "US/CA", "44": "UK", "61": "AU", "49": "DE", "33": "FR",
    "81": "JP", "86": "CN", "91": "IN", "55": "BR", "52": "MX",
    "34": "ES", "39": "IT", "31": "NL", "46": "SE", "47": "NO",
    "45": "DK", "358": "FI", "48": "PL", "7": "RU", "82": "KR",
    "65": "SG", "852": "HK", "353": "IE", "41": "CH", "43": "AT",
    "32": "BE", "351": "PT", "64": "NZ", "27": "ZA", "971": "AE",
    "972": "IL", "60": "MY", "66": "TH", "62": "ID", "63": "PH",
}

# Area code patterns for line type detection (US)
MOBILE_PATTERNS_US = [
    # Most modern US numbers could be mobile or landline,
    # but certain ranges are traditionally mobile
]

# Known VoIP providers
VOIP_INDICATORS = {
    "google_voice": ["747", "209"],
    "twilio": [],
    "bandwidth": [],
}


def analyze_phone(phone: str) -> dict:
    """Analyze a phone number for carrier type, country, validity."""
    if not phone:
        return {"valid": False, "reason": "empty"}

    # Clean
    digits = re.sub(r'[^\d+]', '', str(phone))

    if len(digits) < 7:
        return {"valid": False, "reason": "too_short", "digits": len(digits)}

    # Determine country
    country = "Unknown"
    country_code = ""
    if digits.startswith('+'):
        for code, cname in sorted(COUNTRY_CODES.items(), key=lambda x: -len(x[0])):
            if digits[1:].startswith(code):
                country = cname
                country_code = code
                break
    elif len(digits) == 10:
        country = "US/CA"
        country_code = "1"
    elif len(digits) == 11 and digits.startswith("1"):
        country = "US/CA"
        country_code = "1"

    # Line type heuristic
    line_type = _detect_line_type(digits, country)

    # Format
    formatted = _format_phone(digits, country_code)

    # Activity score (heuristic based on format quality)
    activity_score = _activity_score(digits, line_type)

    return {
        "valid": True,
        "original": phone,
        "digits": digits,
        "formatted": formatted,
        "country": country,
        "country_code": country_code,
        "line_type": line_type,
        "activity_score": activity_score,
        "is_mobile": line_type == "mobile",
        "is_voip": line_type == "voip",
        "is_landline": line_type == "landline",
    }


def analyze_phones_in_df(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Analyze all phone numbers in a DataFrame."""
    df = df.copy()

    phone_col = None
    for col in df.columns:
        if any(x in col.lower() for x in ["phone", "mobile", "cell", "tel"]):
            phone_col = col
            break

    if not phone_col:
        return df, {"error": "No phone column found"}

    results = df[phone_col].apply(lambda x: analyze_phone(str(x)) if pd.notna(x) else analyze_phone(""))

    df["phone_valid"] = results.apply(lambda x: x.get("valid", False))
    df["phone_country"] = results.apply(lambda x: x.get("country", ""))
    df["phone_line_type"] = results.apply(lambda x: x.get("line_type", ""))
    df["phone_activity_score"] = results.apply(lambda x: x.get("activity_score", 0))
    df["phone_formatted"] = results.apply(lambda x: x.get("formatted", ""))

    valid_count = df["phone_valid"].sum()
    line_types = df["phone_line_type"].value_counts().to_dict()
    countries = df["phone_country"].value_counts().to_dict()

    return df, {
        "total_analyzed": len(df),
        "valid_count": int(valid_count),
        "invalid_count": int(len(df) - valid_count),
        "line_type_distribution": line_types,
        "country_distribution": countries,
        "mobile_count": line_types.get("mobile", 0),
        "landline_count": line_types.get("landline", 0),
        "voip_count": line_types.get("voip", 0),
    }


def _detect_line_type(digits: str, country: str) -> str:
    """Detect line type (mobile/landline/voip)."""
    # US/CA heuristic
    if country == "US/CA":
        # Can't reliably distinguish without carrier lookup
        # Use area code heuristics
        area_code = digits[-10:-7] if len(digits) >= 10 else ""
        if area_code in ["800", "888", "877", "866", "855", "844", "833"]:
            return "toll_free"
        if area_code in ["900", "976"]:
            return "premium"
        # Most US numbers are now portable, default to mobile for newer patterns
        return "mobile"

    # UK: mobile starts with 07
    if country == "UK":
        national = digits.lstrip("44").lstrip("+")
        if national.startswith("7"):
            return "mobile"
        return "landline"

    # Default heuristic: longer numbers more likely mobile
    if len(digits) >= 11:
        return "mobile"
    return "landline"


def _format_phone(digits: str, country_code: str) -> str:
    """Format phone to E.164."""
    clean = digits.lstrip("+")
    if country_code and not clean.startswith(country_code):
        clean = country_code + clean
    return "+" + clean


def _activity_score(digits: str, line_type: str) -> float:
    """Heuristic activity score (0-1)."""
    score = 0.5  # baseline

    # Mobile numbers more likely active
    if line_type == "mobile":
        score += 0.2
    elif line_type == "landline":
        score += 0.1
    elif line_type == "voip":
        score += 0.15
    elif line_type == "toll_free":
        score += 0.3  # Business lines usually active

    # Proper length
    if 10 <= len(digits) <= 15:
        score += 0.1

    return round(min(score, 1.0), 2)
