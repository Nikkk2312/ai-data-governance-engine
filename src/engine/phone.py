"""Phone number normalization and validation using Google's libphonenumber.

Numbers are written to new columns (``phone_e164``, ``phone_type``,
``phone_valid``); the original column is left as it was. A number without a
country prefix is read using the record's own country when the list has one,
and the default region otherwise.
"""

from __future__ import annotations

import re

import pandas as pd

try:
    import phonenumbers
    from phonenumbers import carrier, geocoder
    HAS_PHONENUMBERS = True
except ImportError:
    HAS_PHONENUMBERS = False

try:
    import pycountry
    HAS_PYCOUNTRY = True
except ImportError:
    HAS_PYCOUNTRY = False

from engine import columns as cols
from engine.audit import AuditLog

_COUNTRY_TO_REGION = {
    "united states": "US", "usa": "US", "us": "US", "united kingdom": "GB", "uk": "GB",
    "south korea": "KR", "russia": "RU", "turkey": "TR", "czech republic": "CZ",
    "vietnam": "VN", "taiwan": "TW", "iran": "IR", "netherlands": "NL",
}
_region_cache: dict[str, str | None] = {}


def region_for_country(country) -> str | None:
    """Two-letter region code for a country name or code, or None when it is not recognised."""
    key = cols.text(country).lower()
    if not key:
        return None
    if key in _region_cache:
        return _region_cache[key]
    region = _COUNTRY_TO_REGION.get(key)
    if region is None and HAS_PYCOUNTRY:
        try:
            region = pycountry.countries.lookup(key).alpha_2
        except LookupError:
            region = None
    _region_cache[key] = region
    return region


def _clean_input(phone) -> str:
    """Phone cell as text. Numbers read from a spreadsheet as floats lose their ".0"."""
    if isinstance(phone, float) and phone == phone and phone.is_integer():
        return str(int(phone))
    value = cols.text(phone)
    return re.sub(r"\.0$", "", value) if re.fullmatch(r"\d+\.0", value) else value


def normalize_phone(phone: str | None, default_region: str = "US") -> dict:
    """Normalize a phone number to E.164 format.

    Returns dict with e164, national, international, country_code, is_valid.
    ``e164`` is only filled when the number is at least a possible number, so
    junk never gets a plus sign put in front of it.
    """
    result = {
        "e164": None,
        "national": None,
        "international": None,
        "country_code": None,
        "is_valid": False,
        "original": phone,
    }

    phone = _clean_input(phone)
    if not phone:
        return result

    if not HAS_PHONENUMBERS:
        # Without the library we can tidy the digits but cannot vouch for the number
        digits = re.sub(r"[^\d+]", "", phone)
        if digits.startswith("+") and 8 <= len(digits) - 1 <= 15:
            result["e164"] = digits
        return result

    try:
        parsed = phonenumbers.parse(phone, default_region or None)
    except phonenumbers.NumberParseException:
        return result

    result["is_valid"] = phonenumbers.is_valid_number(parsed)
    result["country_code"] = parsed.country_code
    if result["is_valid"] or phonenumbers.is_possible_number(parsed):
        result["e164"] = phonenumbers.format_number(parsed, phonenumbers.PhoneNumberFormat.E164)
        result["national"] = phonenumbers.format_number(parsed, phonenumbers.PhoneNumberFormat.NATIONAL)
        result["international"] = phonenumbers.format_number(parsed, phonenumbers.PhoneNumberFormat.INTERNATIONAL)

    return result


def validate_phone(phone: str | None, default_region: str = "US") -> dict:
    """Validate a phone number and get carrier/type info."""
    result = {
        "is_valid": False,
        "phone_type": None,  # mobile, fixed_line, voip, toll_free, etc.
        "carrier_name": None,
        "country": None,
        "region": None,
    }

    phone = _clean_input(phone)
    if not phone or not HAS_PHONENUMBERS:
        return result

    try:
        parsed = phonenumbers.parse(phone, default_region or None)
        result["is_valid"] = phonenumbers.is_valid_number(parsed)

        if result["is_valid"]:
            # Phone type
            ptype = phonenumbers.number_type(parsed)
            type_map = {
                phonenumbers.PhoneNumberType.MOBILE: "mobile",
                phonenumbers.PhoneNumberType.FIXED_LINE: "fixed_line",
                phonenumbers.PhoneNumberType.FIXED_LINE_OR_MOBILE: "fixed_line_or_mobile",
                phonenumbers.PhoneNumberType.TOLL_FREE: "toll_free",
                phonenumbers.PhoneNumberType.PREMIUM_RATE: "premium_rate",
                phonenumbers.PhoneNumberType.VOIP: "voip",
                phonenumbers.PhoneNumberType.PERSONAL_NUMBER: "personal",
                phonenumbers.PhoneNumberType.PAGER: "pager",
                phonenumbers.PhoneNumberType.UAN: "uan",
                phonenumbers.PhoneNumberType.SHARED_COST: "shared_cost",
            }
            result["phone_type"] = type_map.get(ptype, "unknown")

            # Carrier
            try:
                result["carrier_name"] = carrier.name_for_number(parsed, "en") or None
            except Exception:
                pass

            # Country/region
            try:
                result["country"] = geocoder.country_name_for_number(parsed, "en") or None
                result["region"] = geocoder.description_for_number(parsed, "en") or None
            except Exception:
                pass

    except phonenumbers.NumberParseException:
        pass

    return result


def normalize_phones_in_dataframe(df: pd.DataFrame, audit: AuditLog | None = None,
                                  default_region: str = "US") -> pd.DataFrame:
    """Normalize all phone columns in a DataFrame to E.164 format.

    Safe to run more than once: only source phone columns are read, never the
    ``_e164`` / ``_type`` / ``_valid`` columns this function adds.
    """
    df = df.copy()
    phone_cols = cols.phone_columns(df)
    country_cols = cols.country_columns(df)
    country_col = country_cols[0] if country_cols else None

    summary = {"phone_columns": phone_cols, "numbers_found": 0, "valid": 0, "invalid": 0,
               "library": "libphonenumber" if HAS_PHONENUMBERS else "not installed (numbers tidied, not validated)"}

    for col in phone_cols:
        e164, types, valid = [], [], []

        for idx in df.index:
            val = _clean_input(df.at[idx, col])
            if not val:
                e164.append(None)
                types.append(None)
                valid.append(None)
                continue

            region = (region_for_country(df.at[idx, country_col]) if country_col else None) or default_region
            norm = normalize_phone(val, region)
            validation = validate_phone(val, region)

            summary["numbers_found"] += 1
            summary["valid" if norm["is_valid"] else "invalid"] += 1
            e164.append(norm["e164"])
            types.append(validation.get("phone_type"))
            valid.append(bool(norm["is_valid"]) if HAS_PHONENUMBERS else None)

            if audit is not None and norm["e164"] and norm["e164"] != val:
                audit.log(idx, f"{col}_e164", val, norm["e164"], "normalize", "phone_normalizer",
                          1.0 if norm["is_valid"] else 0.5)

        df[f"{col}_e164"] = pd.Series(e164, index=df.index, dtype=object)
        df[f"{col}_type"] = pd.Series(types, index=df.index, dtype=object)
        df[f"{col}_valid"] = pd.Series(valid, index=df.index, dtype=object)

    df.attrs["phone"] = summary
    return df
