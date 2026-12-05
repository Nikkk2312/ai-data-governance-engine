"""Compliance module: PII detection, GDPR/CCPA flagging, data masking.

These are screening aids. A flag means "this record probably falls under the
rule, look at it", based on the country, the email ending and the phone prefix.
It is not legal advice and not proof of residency.
"""

from __future__ import annotations

import hashlib
import re

import pandas as pd

from engine import columns as cols

try:
    import pycountry
    HAS_PYCOUNTRY = True
except ImportError:
    HAS_PYCOUNTRY = False


# PII patterns for auto-detection in cell values
PII_PATTERNS = {
    "ssn": r"\b\d{3}-\d{2}-\d{4}\b",
    "credit_card": r"\b(?:\d{4}[-\s]?){3}\d{4}\b",
    "ip_address": r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b",
    "phone_number": r"^\+?[\d\s\-\.\(\)]{10,20}$",
}
_DATE_LIKE = re.compile(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}|^\d{1,2}[-/]\d{1,2}[-/]\d{2,4}")

# Field names that likely contain PII. Matched as whole words of the column name,
# so "ssn" does not fire on "BusinessName" and "dob" does not fire on "adobe_user".
PII_FIELD_NAMES = {
    "high": ["ssn", "social_security", "credit_card", "card_number", "cvv", "password",
             "secret", "token", "api_key", "passport", "drivers_license", "bank_account",
             "routing_number", "date_of_birth", "dob", "birth_date", "birthday"],
    "medium": ["email", "e_mail", "phone", "mobile", "telephone", "address", "street", "zip", "postal",
               "postcode", "first_name", "last_name", "full_name", "name", "surname", "ip_address",
               "device_id", "linkedin"],
    "low": ["city", "state", "country", "company", "title", "department"],
}
_NOT_PERSONAL_NAMES = ("company", "account", "organization", "organisation", "business", "file",
                       "campaign", "product", "plan", "list", "source", "owner_team")

# EU and UK country endings and phone prefixes for GDPR detection
EU_TLDS = {
    ".de", ".fr", ".it", ".es", ".nl", ".be", ".pt", ".at", ".fi", ".ie",
    ".gr", ".se", ".dk", ".pl", ".cz", ".hu", ".ro", ".bg", ".hr", ".sk",
    ".si", ".lt", ".lv", ".ee", ".cy", ".lu", ".mt", ".eu", ".uk",
}

EU_PHONE_PREFIXES = {
    "+49", "+33", "+39", "+34", "+31", "+32", "+351", "+43", "+358", "+353",
    "+30", "+46", "+45", "+48", "+420", "+36", "+40", "+359", "+385", "+421",
    "+386", "+370", "+371", "+372", "+357", "+352", "+356", "+44",
}

# EU member states, the three other EEA states, and the UK (which keeps its own GDPR)
GDPR_COUNTRY_CODES = {
    "AT", "BE", "BG", "HR", "CY", "CZ", "DK", "EE", "FI", "FR", "DE", "GR", "HU", "IE", "IT",
    "LV", "LT", "LU", "MT", "NL", "PL", "PT", "RO", "SK", "SI", "ES", "SE",
    "IS", "LI", "NO", "GB",
}
_COUNTRY_ALIASES = {"UK": "GB", "UNITED KINGDOM": "GB", "GREAT BRITAIN": "GB", "ENGLAND": "GB",
                    "CZECH REPUBLIC": "CZ", "HOLLAND": "NL", "DEUTSCHLAND": "DE"}

# California area codes for CCPA detection
CA_AREA_CODES = {
    "209", "213", "279", "310", "323", "341", "350", "408", "415", "424",
    "442", "510", "530", "559", "562", "619", "626", "628", "650", "657",
    "661", "669", "707", "714", "747", "760", "805", "818", "820", "831",
    "840", "858", "909", "916", "925", "949", "951",
}

_country_code_cache: dict[str, str | None] = {}


def _country_code(value) -> str | None:
    """ISO two-letter code for a country given as a code or a name."""
    key = cols.text(value).upper()
    if not key:
        return None
    if key in _country_code_cache:
        return _country_code_cache[key]
    code = _COUNTRY_ALIASES.get(key)
    if code is None and len(key) == 2 and key.isalpha():
        code = key
    if code is None and HAS_PYCOUNTRY:
        try:
            code = pycountry.countries.lookup(key).alpha_2
        except LookupError:
            code = None
    _country_code_cache[key] = code
    return code


def _name_has(col_norm: str, name: str) -> bool:
    return re.search(rf"(?:^|_){re.escape(name)}(?:_|$)", col_norm) is not None


def _luhn_ok(digits: str) -> bool:
    total, double = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if double:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
        double = not double
    return len(digits) >= 13 and total % 10 == 0


def _pattern_hits(sample: pd.Series, pattern_name: str) -> int:
    pattern = PII_PATTERNS[pattern_name]
    if pattern_name == "phone_number":
        def looks_like_phone(value: str) -> bool:
            value = value.strip()
            if _DATE_LIKE.match(value) or not re.match(pattern, value):
                return False
            digits = re.sub(r"\D", "", value)
            # a bare run of digits is more likely an id or a count than a phone number
            return 10 <= len(digits) <= 15 and (value.startswith("+") or not value.isdigit() or len(digits) == 10)
        return int(sample.map(looks_like_phone).sum())
    if pattern_name == "credit_card":
        def looks_like_card(value: str) -> bool:
            match = re.search(pattern, value)
            return bool(match) and _luhn_ok(re.sub(r"\D", "", match.group(0)))
        return int(sample.map(looks_like_card).sum())
    return int(sample.str.contains(pattern, regex=True, na=False).sum())


def detect_pii_columns(df: pd.DataFrame) -> list[dict]:
    """Scan column names and sample data for PII indicators.

    Only the columns that came with the data are reported. Columns this engine
    adds (for example ``email_normalized``) carry the same data as their source
    column and are listed under ``also_in``.
    """
    findings = []

    for col in cols.source_columns(df):
        col_lower = re.sub(r"[^a-z0-9]+", "_", str(col).lower()).strip("_")

        # Check field name
        severity = None
        for level, names in PII_FIELD_NAMES.items():
            if any(_name_has(col_lower, name) for name in names):
                if level == "medium" and any(_name_has(col_lower, n) for n in _NOT_PERSONAL_NAMES) \
                        and not any(_name_has(col_lower, n) for n in ("email", "phone", "mobile", "address")):
                    continue
                severity = level
                break

        # Check data patterns (sample first 100 filled values of text columns)
        pattern_matches = []
        if cols.is_text_column(df[col]):
            sample = df[col][df[col].map(cols.is_filled)].head(100).astype(str)
            minimum = max(1, len(sample) // 5)  # a pattern must show up in a fifth of the sample
            for pattern_name in PII_PATTERNS:
                matches = _pattern_hits(sample, pattern_name) if len(sample) else 0
                if matches >= minimum:
                    pattern_matches.append({"pattern": pattern_name, "matches": matches})
                    high = pattern_name in ("ssn", "credit_card")
                    if severity is None or (high and severity != "high"):
                        severity = "high" if high else (severity or "medium")

        if severity:
            derived = [c for c in df.columns if c != col and str(c).startswith(f"{col}_") and cols.is_derived(c)
                       and str(c).endswith(("_normalized", "_e164", "_canonical", "_clean"))]
            findings.append({
                "column": col,
                "pii_severity": severity,
                "pattern_matches": pattern_matches,
                "also_in": derived,
                "recommendation": "mask" if severity == "high" else "review",
            })

    return findings


def _phone_text(df: pd.DataFrame, idx, col: str) -> str:
    """Best phone value for a record: the E.164 copy when it exists, else the raw value."""
    e164 = f"{col}_e164"
    if e164 in df.columns and cols.is_filled(df.at[idx, e164]):
        return cols.text(df.at[idx, e164])
    value = df.at[idx, col]
    if isinstance(value, float) and value == value and value.is_integer():
        return str(int(value))
    value = cols.text(value)
    value = re.sub(r"\.0$", "", value) if re.fullmatch(r"\d+\.0", value) else value
    return "+" + value[2:] if value.startswith("00") else value


def detect_gdpr_records(df: pd.DataFrame) -> pd.DataFrame:
    """Flag records that likely fall under GDPR or UK GDPR, with the reason."""
    df = df.copy()
    email_cols = cols.email_columns(df)
    phone_cols = cols.phone_columns(df)
    country_cols = cols.country_columns(df) + [c for c in df.columns if str(c).lower() in ("country_code", "countrycode")]

    flags, reasons_out = [], []
    for idx in df.index:
        reasons = []

        # Check email ending
        for col in email_cols:
            val = cols.text(df.at[idx, col]).lower()
            if "@" in val:
                tld = "." + val.rsplit("@", 1)[1].rsplit(".", 1)[-1]
                if tld in EU_TLDS:
                    reasons.append(f"EU/UK email ending ({tld})")

        # Check phone prefix (longest prefix first so +358 is not read as +35)
        for col in phone_cols:
            phone_str = _phone_text(df, idx, col).replace(" ", "")
            if phone_str.startswith("+"):
                for prefix in sorted(EU_PHONE_PREFIXES, key=len, reverse=True):
                    if phone_str.startswith(prefix):
                        reasons.append(f"EU/UK phone prefix ({prefix})")
                        break

        # Check country field
        for col in country_cols:
            code = _country_code(df.at[idx, col])
            if code in GDPR_COUNTRY_CODES:
                reasons.append(f"EU/UK country ({cols.text(df.at[idx, col])})")

        reasons = list(dict.fromkeys(reasons))
        flags.append(bool(reasons))
        reasons_out.append("; ".join(reasons[:3]) if reasons else None)

    df["gdpr_flag"] = pd.Series(flags, index=df.index, dtype=bool)
    df["gdpr_reason"] = pd.Series(reasons_out, index=df.index, dtype=object)
    return df


def detect_ccpa_records(df: pd.DataFrame) -> pd.DataFrame:
    """Flag records that likely fall under CCPA jurisdiction (California)."""
    df = df.copy()
    state_cols = [c for c in df.columns if str(c).lower() in ("state", "province", "region", "state_province", "state_code")]
    phone_cols = cols.phone_columns(df)

    flags = []
    for idx in df.index:
        flagged = False

        # Check state field
        for col in state_cols:
            if cols.text(df.at[idx, col]).upper() in ("CA", "CALIFORNIA"):
                flagged = True
                break

        # Check phone area code: North American numbers only
        if not flagged:
            for col in phone_cols:
                phone_str = _phone_text(df, idx, col)
                digits = re.sub(r"\D", "", phone_str)
                area = None
                if phone_str.startswith("+"):
                    if phone_str.startswith("+1") and len(digits) == 11:
                        area = digits[1:4]
                elif len(digits) == 10:
                    area = digits[:3]
                elif len(digits) == 11 and digits.startswith("1"):
                    area = digits[1:4]
                if area in CA_AREA_CODES:
                    flagged = True
                    break

        flags.append(flagged)

    df["ccpa_flag"] = pd.Series(flags, index=df.index, dtype=bool)
    return df


def mask_column(series: pd.Series, method: str = "hash", salt: str = "") -> pd.Series:
    """Mask a column's values.

    Methods:
    - hash: shortened SHA-256. One-way, but short values such as phone numbers
      can still be recovered by trying every possibility. Pass a secret ``salt``
      to make that impractical.
    - partial: Show first/last chars only
    - redact: Replace with [REDACTED]
    """
    if method == "hash":
        return series.map(
            lambda x: hashlib.sha256((salt + str(x)).encode()).hexdigest()[:16] if cols.is_filled(x) else None
        ).astype(object)
    elif method == "partial":
        def partial_mask(val):
            if not cols.is_filled(val):
                return None
            s = str(val)
            if len(s) <= 4:
                return "***"
            return s[:2] + "*" * (len(s) - 4) + s[-2:]
        return series.map(partial_mask).astype(object)
    elif method == "redact":
        return series.map(lambda x: "[REDACTED]" if cols.is_filled(x) else None).astype(object)
    return series


def run_compliance_scan(df: pd.DataFrame) -> dict:
    """Run full compliance scan and return report."""
    pii_findings = detect_pii_columns(df)

    df_gdpr = detect_gdpr_records(df)
    gdpr_count = int(df_gdpr["gdpr_flag"].sum())

    df_ccpa = detect_ccpa_records(df)
    ccpa_count = int(df_ccpa["ccpa_flag"].sum())

    # Risk score: 0 (clean) to 100 (critical)
    high_pii = sum(1 for f in pii_findings if f["pii_severity"] == "high")
    medium_pii = sum(1 for f in pii_findings if f["pii_severity"] == "medium")
    risk_score = min(100, high_pii * 30 + medium_pii * 10 + (gdpr_count > 0) * 15 + (ccpa_count > 0) * 10)

    return {
        "pii_findings": pii_findings,
        "pii_columns_detected": len(pii_findings),
        "high_risk_columns": high_pii,
        "medium_risk_columns": medium_pii,
        "gdpr_records": gdpr_count,
        "gdpr_percentage": round(gdpr_count / len(df) * 100, 1) if len(df) > 0 else 0,
        "ccpa_records": ccpa_count,
        "ccpa_percentage": round(ccpa_count / len(df) * 100, 1) if len(df) > 0 else 0,
        "compliance_risk_score": risk_score,
        "total_records": len(df),
        "note": "Screening only: flags are based on country, email ending and phone prefix. Not legal advice.",
    }


def apply_compliance(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Run compliance scan and apply GDPR/CCPA flags to the dataframe."""
    report = run_compliance_scan(df)
    df = detect_gdpr_records(df)
    df = detect_ccpa_records(df)
    return df, report
