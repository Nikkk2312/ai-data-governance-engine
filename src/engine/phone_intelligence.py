"""Phone intelligence: validity, country, line type and carrier from the numbering plan.

Everything here is read offline from the public numbering-plan data in the
``phonenumbers`` library. No carrier is called and no number is dialled, so:

- line type and carrier are what the plan says for the number range. A number
  that was ported to another carrier still shows its first one.
- ``activity_score`` is not a measure of activity. It is a fixed number per
  line type and is marked as simulated in every result.
- a number with no country code is only checked when the country is known
  (from the record's country column or ``default_region``). No country is
  assumed.
"""

from __future__ import annotations

import re

import pandas as pd

from engine.columns import country_columns, is_filled, phone_columns, text
from engine.tld_country import country_code as _country_code

try:
    import phonenumbers
    from phonenumbers import carrier as _carrier, geocoder as _geocoder
    HAS_PHONENUMBERS = True
except ImportError:  # pragma: no cover - phonenumbers is a declared dependency
    HAS_PHONENUMBERS = False


# Country calling code to country, used only when the phonenumbers library is missing
COUNTRY_CODES = {
    "1": "US/CA", "44": "UK", "61": "AU", "49": "DE", "33": "FR",
    "81": "JP", "86": "CN", "91": "IN", "55": "BR", "52": "MX",
    "34": "ES", "39": "IT", "31": "NL", "46": "SE", "47": "NO",
    "45": "DK", "358": "FI", "48": "PL", "7": "RU", "82": "KR",
    "65": "SG", "852": "HK", "353": "IE", "41": "CH", "43": "AT",
    "32": "BE", "351": "PT", "64": "NZ", "27": "ZA", "971": "AE",
    "972": "IL", "60": "MY", "66": "TH", "62": "ID", "63": "PH",
}

ACTIVITY_NOTE = (
    "activity_score is a fixed number per line type, not a measure of real activity. "
    "Line type and carrier come from the public numbering plan and can be out of date for ported numbers."
)

def _clean(phone) -> str:
    """Phone cell as text. A number read from a spreadsheet as a float loses its ".0"."""
    if isinstance(phone, bool) or not is_filled(phone):
        return ""
    if isinstance(phone, float) and phone.is_integer():
        return str(int(phone))
    value = text(phone)
    return re.sub(r"\.0$", "", value) if re.fullmatch(r"\+?\d+\.0", value) else value


def _region(country) -> str | None:
    """Two-letter region code for a country name or code, or None when it is not recognised."""
    return _country_code(country)


def _line_type(parsed) -> str:
    kinds = phonenumbers.PhoneNumberType
    return {
        kinds.MOBILE: "mobile",
        kinds.FIXED_LINE: "landline",
        kinds.FIXED_LINE_OR_MOBILE: "landline_or_mobile",
        kinds.TOLL_FREE: "toll_free",
        kinds.PREMIUM_RATE: "premium",
        kinds.VOIP: "voip",
        kinds.SHARED_COST: "shared_cost",
        kinds.PERSONAL_NUMBER: "personal",
        kinds.PAGER: "pager",
        kinds.UAN: "uan",
        kinds.VOICEMAIL: "voicemail",
    }.get(phonenumbers.number_type(parsed), "unknown")


def analyze_phone(phone: str, default_region: str = None) -> dict:
    """Analyze a phone number: validity, country, line type and carrier.

    ``default_region`` is the two-letter country to read a number with no
    country code in ("US", "IN"). Without it such a number is reported with
    ``reason: "country_unknown"`` and is not given a country code.
    """
    cleaned = _clean(phone)
    if not cleaned:
        return {"valid": False, "reason": "empty"}

    digits = re.sub(r"[^\d+]", "", cleaned)
    digit_count = len(digits.lstrip("+"))

    if digit_count < 7:
        return {"valid": False, "reason": "too_short", "digits": digit_count}

    if not HAS_PHONENUMBERS:
        return {"valid": False, "reason": "phonenumbers_not_installed", "original": phone, "digits": digits,
                "formatted": digits, "country": "Unknown", "country_code": "", "line_type": "unknown",
                "activity_score": None, "activity_score_simulated": True, "is_mobile": False,
                "is_voip": False, "is_landline": False, "carrier": None,
                "note": "The phonenumbers library is not installed, so the number was not checked."}

    region = _region(default_region) if default_region else None
    parsed = None
    try:
        if digits.startswith("+"):
            parsed = phonenumbers.parse(digits, None)
        elif region:
            parsed = phonenumbers.parse(cleaned, region)
        elif digit_count == 11 and digits.startswith("1"):
            # Eleven digits that start with 1: the North American code is written out already
            candidate = phonenumbers.parse("+" + digits, None)
            parsed = candidate if phonenumbers.is_valid_number(candidate) else None
    except phonenumbers.NumberParseException:
        parsed = None

    if parsed is None:
        unknown = not digits.startswith("+") and not region
        return {
            "valid": False,
            "reason": "country_unknown" if unknown else "not_a_phone_number",
            "original": phone,
            "digits": digits,
            "formatted": digits,  # left as given: no country code is made up
            "country": "Unknown",
            "country_code": "",
            "line_type": "unknown",
            "activity_score": None,
            "activity_score_simulated": True,
            "is_mobile": False,
            "is_voip": False,
            "is_landline": False,
            "carrier": None,
            "note": ("No country code and no country given, so the number could not be checked."
                     if unknown else "The number could not be read as a phone number."),
        }

    valid = bool(phonenumbers.is_valid_number(parsed))
    possible = bool(phonenumbers.is_possible_number(parsed))
    line_type = _line_type(parsed) if valid else "unknown"
    country = phonenumbers.region_code_for_number(parsed) or "Unknown"
    formatted = (phonenumbers.format_number(parsed, phonenumbers.PhoneNumberFormat.E164)
                 if valid or possible else digits)

    try:
        carrier_name = _carrier.name_for_number(parsed, "en") or None
    except Exception:
        carrier_name = None
    try:
        country_name = _geocoder.country_name_for_number(parsed, "en") or None
    except Exception:
        country_name = None

    result = {
        "valid": valid,
        "original": phone,
        "digits": digits,
        "formatted": formatted,
        "country": country,
        "country_name": country_name,
        "country_code": str(parsed.country_code),
        "line_type": line_type,
        "carrier": carrier_name,
        "activity_score": _activity_score(digits, line_type) if valid else None,
        "activity_score_simulated": True,
        "is_mobile": line_type == "mobile",
        "is_voip": line_type == "voip",
        "is_landline": line_type == "landline",
        "note": ACTIVITY_NOTE,
    }
    if not valid:
        result["reason"] = "not_valid_for_country"
    return result


def analyze_phones_in_df(df: pd.DataFrame, default_region: str = None) -> tuple[pd.DataFrame, dict]:
    """Analyze the phone numbers in a DataFrame.

    A number with no country code is read with the country on its own row
    when the data has a country column. Rows without a country fall back to
    ``default_region``, or to the most common country in the list. When no
    country is known at all, such a number is reported as not checked.
    """
    df = df.copy()

    found = phone_columns(df)
    phone_col = found[0] if found else None

    if not phone_col:
        return df, {"error": "No phone column found"}

    countries = country_columns(df)
    row_regions = [_region(v) for v in df[countries[0]].tolist()] if countries else [None] * len(df)
    fallback = _region(default_region) if default_region else None
    fallback_source = "default_region" if fallback else None
    if fallback is None:
        known = [r for r in row_regions if r]
        if known:
            fallback = max(sorted(set(known)), key=known.count)
            fallback_source = "most common country in the list"

    results = [analyze_phone(value, region or fallback)
               for value, region in zip(df[phone_col].tolist(), row_regions)]

    df["phone_valid"] = pd.Series([bool(r.get("valid", False)) for r in results], index=df.index, dtype=bool)
    df["phone_country"] = pd.Series([r.get("country", "") for r in results], index=df.index, dtype=object)
    df["phone_line_type"] = pd.Series([r.get("line_type", "") for r in results], index=df.index, dtype=object)
    df["phone_carrier"] = pd.Series([r.get("carrier") for r in results], index=df.index, dtype=object)
    df["phone_activity_score"] = pd.Series([r.get("activity_score") for r in results], index=df.index, dtype=float)
    df["phone_formatted"] = pd.Series([r.get("formatted", "") for r in results], index=df.index, dtype=object)

    valid_count = int(df["phone_valid"].sum())
    filled = [r for r in results if r.get("reason") != "empty"]
    line_types = pd.Series([r.get("line_type", "") for r in filled], dtype=object).value_counts().to_dict()
    country_counts = pd.Series([r.get("country", "") for r in filled], dtype=object).value_counts().to_dict()
    unknown_country = sum(1 for r in results if r.get("reason") == "country_unknown")

    report = {
        "total_analyzed": len(df),
        "valid_count": valid_count,
        "invalid_count": int(len(df) - valid_count),
        "line_type_distribution": line_types,
        "country_distribution": country_counts,
        "mobile_count": line_types.get("mobile", 0),
        "landline_count": line_types.get("landline", 0),
        "voip_count": line_types.get("voip", 0),
        "phone_column_used": phone_col,
        "empty_count": len(results) - len(filled),
        "country_unknown_count": unknown_country,
        "fallback_region": fallback,
        "fallback_region_source": fallback_source,
        "simulated_fields": ["phone_activity_score"],
        "note": ACTIVITY_NOTE,
    }
    if unknown_country:
        report["country_note"] = (
            f"{unknown_country} numbers have no country code and no country on record, so they "
            f"were not checked. Pass default_region to read them as national numbers."
        )
    return df, report


def _detect_line_type(digits: str, country: str) -> str:
    """Line type for a number given as digits. Kept for older callers. See ``analyze_phone``.

    ``country`` may be a two-letter code, or the older labels "US/CA" and "UK".
    """
    region = {"US/CA": "US", "UK": "GB"}.get(country, country)
    result = analyze_phone(digits, default_region=region if region and region != "Unknown" else None)
    return result.get("line_type", "unknown")


def _format_phone(digits: str, country_code: str) -> str:
    """Format phone to E.164 when the country code is known. Without one the digits are left as they are."""
    clean = digits.lstrip("+")
    if digits.startswith("+"):
        return "+" + clean
    if not country_code:
        return clean
    if not clean.startswith(country_code):
        clean = country_code + clean
    return "+" + clean


def _activity_score(digits: str, line_type: str) -> float:
    """A fixed number per line type (0 to 1). Not a measure of real activity: nothing is looked up."""
    score = 0.5  # baseline

    if line_type == "mobile":
        score += 0.2
    elif line_type in ("landline", "landline_or_mobile"):
        score += 0.1
    elif line_type == "voip":
        score += 0.15
    elif line_type == "toll_free":
        score += 0.3

    # Proper length
    if 10 <= len(digits.lstrip("+")) <= 15:
        score += 0.1

    return round(min(score, 1.0), 2)
