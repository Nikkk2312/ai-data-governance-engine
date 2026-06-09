"""Phone number normalization and validation using Google's libphonenumber."""

from __future__ import annotations

import pandas as pd

try:
    import phonenumbers
    from phonenumbers import carrier, geocoder, number_type
    HAS_PHONENUMBERS = True
except ImportError:
    HAS_PHONENUMBERS = False

from engine.audit import AuditLog


def normalize_phone(phone: str | None, default_region: str = "US") -> dict:
    """Normalize a phone number to E.164 format.

    Returns dict with e164, national, international, country_code, is_valid.
    """
    result = {
        "e164": None,
        "national": None,
        "international": None,
        "country_code": None,
        "is_valid": False,
        "original": phone,
    }

    if not phone or not isinstance(phone, str):
        return result

    phone = phone.strip()
    if not phone:
        return result

    if not HAS_PHONENUMBERS:
        # Basic cleanup without library
        cleaned = "".join(c for c in phone if c.isdigit() or c == "+")
        result["e164"] = cleaned
        return result

    try:
        parsed = phonenumbers.parse(phone, default_region)
        result["is_valid"] = phonenumbers.is_valid_number(parsed)
        result["e164"] = phonenumbers.format_number(parsed, phonenumbers.PhoneNumberFormat.E164)
        result["national"] = phonenumbers.format_number(parsed, phonenumbers.PhoneNumberFormat.NATIONAL)
        result["international"] = phonenumbers.format_number(parsed, phonenumbers.PhoneNumberFormat.INTERNATIONAL)
        result["country_code"] = parsed.country_code
    except phonenumbers.NumberParseException:
        pass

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

    if not phone or not isinstance(phone, str) or not HAS_PHONENUMBERS:
        return result

    try:
        parsed = phonenumbers.parse(phone.strip(), default_region)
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


def normalize_phones_in_dataframe(df: pd.DataFrame, audit: AuditLog, default_region: str = "US") -> pd.DataFrame:
    """Normalize all phone columns in a DataFrame to E.164 format."""
    df = df.copy()
    phone_cols = [c for c in df.columns if "phone" in c.lower() and "normalized" not in c.lower() and "type" not in c.lower()]

    for col in phone_cols:
        norm_col = f"{col}_e164"
        type_col = f"{col}_type"
        valid_col = f"{col}_valid"

        df[norm_col] = None
        df[type_col] = None
        df[valid_col] = None

        for idx in range(len(df)):
            val = df.at[idx, col]
            if pd.isna(val):
                continue

            norm = normalize_phone(str(val), default_region)
            validation = validate_phone(str(val), default_region)

            if norm["e164"]:
                df.at[idx, norm_col] = norm["e164"]
                audit.log(idx, norm_col, None, norm["e164"], "normalize", "phone_normalizer", 1.0 if norm["is_valid"] else 0.5)

            df.at[idx, type_col] = validation.get("phone_type")
            df.at[idx, valid_col] = validation.get("is_valid", False)

    return df
