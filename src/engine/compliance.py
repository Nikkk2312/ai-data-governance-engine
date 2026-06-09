"""Compliance module — PII detection, GDPR/CCPA flagging, data masking, opt-out management."""

from __future__ import annotations

import hashlib
import re

import pandas as pd


# PII patterns for auto-detection
PII_PATTERNS = {
    "ssn": r"\b\d{3}-\d{2}-\d{4}\b",
    "credit_card": r"\b(?:\d{4}[-\s]?){3}\d{4}\b",
    "date_of_birth": r"\b(?:0[1-9]|1[0-2])/(?:0[1-9]|[12]\d|3[01])/(?:19|20)\d{2}\b",
    "ip_address": r"\b(?:\d{1,3}\.){3}\d{1,3}\b",
    "phone_number": r"\b\+?\d{1,3}[-.\s]?\(?\d{1,4}\)?[-.\s]?\d{1,4}[-.\s]?\d{1,9}\b",
}

# Field names that likely contain PII
PII_FIELD_NAMES = {
    "high": ["ssn", "social_security", "credit_card", "card_number", "cvv", "password",
             "secret", "token", "api_key", "passport", "drivers_license", "bank_account",
             "routing_number", "date_of_birth", "dob", "birth_date"],
    "medium": ["email", "phone", "mobile", "address", "street", "zip", "postal",
               "first_name", "last_name", "full_name", "ip_address", "device_id"],
    "low": ["city", "state", "country", "company", "title", "department"],
}

# EU country TLDs and phone prefixes for GDPR detection
EU_TLDS = {
    ".de", ".fr", ".it", ".es", ".nl", ".be", ".pt", ".at", ".fi", ".ie",
    ".gr", ".se", ".dk", ".pl", ".cz", ".hu", ".ro", ".bg", ".hr", ".sk",
    ".si", ".lt", ".lv", ".ee", ".cy", ".lu", ".mt", ".eu",
}

EU_PHONE_PREFIXES = {
    "+49", "+33", "+39", "+34", "+31", "+32", "+351", "+43", "+358", "+353",
    "+30", "+46", "+45", "+48", "+420", "+36", "+40", "+359", "+385", "+421",
    "+386", "+370", "+371", "+372", "+357", "+352", "+356", "+44",
}

# California area codes for CCPA detection
CA_AREA_CODES = {
    "209", "213", "279", "310", "323", "341", "350", "408", "415", "424",
    "442", "510", "530", "559", "562", "619", "626", "628", "650", "657",
    "661", "669", "707", "714", "747", "760", "805", "818", "820", "831",
    "840", "858", "909", "916", "925", "949", "951",
}


def detect_pii_columns(df: pd.DataFrame) -> list[dict]:
    """Scan column names and sample data for PII indicators."""
    findings = []

    for col in df.columns:
        col_lower = col.lower().replace(" ", "_").replace("-", "_")

        # Check field name
        severity = None
        for level, names in PII_FIELD_NAMES.items():
            if any(name in col_lower for name in names):
                severity = level
                break

        # Check data patterns (sample first 100 rows)
        pattern_matches = []
        sample = df[col].dropna().head(100).astype(str)
        for pattern_name, pattern in PII_PATTERNS.items():
            matches = sample.str.contains(pattern, regex=True, na=False).sum()
            if matches > 0:
                pattern_matches.append({"pattern": pattern_name, "matches": int(matches)})
                if severity is None:
                    severity = "high" if pattern_name in ("ssn", "credit_card") else "medium"

        if severity:
            findings.append({
                "column": col,
                "pii_severity": severity,
                "pattern_matches": pattern_matches,
                "recommendation": "mask" if severity == "high" else "review",
            })

    return findings


def detect_gdpr_records(df: pd.DataFrame) -> pd.DataFrame:
    """Flag records that likely fall under GDPR jurisdiction."""
    df = df.copy()
    df["gdpr_flag"] = False
    df["gdpr_reason"] = None

    for idx in range(len(df)):
        reasons = []

        # Check email TLD
        for col in df.columns:
            if "email" in col.lower():
                val = df.at[idx, col]
                if pd.notna(val) and isinstance(val, str) and "@" in val:
                    domain = val.split("@")[1].lower()
                    tld = "." + domain.split(".")[-1]
                    if tld in EU_TLDS:
                        reasons.append(f"EU email TLD ({tld})")

        # Check phone prefix
        for col in df.columns:
            if "phone" in col.lower():
                val = df.at[idx, col]
                if pd.notna(val):
                    phone_str = str(val).strip()
                    for prefix in EU_PHONE_PREFIXES:
                        if phone_str.startswith(prefix):
                            reasons.append(f"EU phone prefix ({prefix})")
                            break

        # Check country field
        for col in df.columns:
            if col.lower() in ("country", "country_code", "region"):
                val = df.at[idx, col]
                if pd.notna(val):
                    val_str = str(val).strip().upper()
                    eu_countries = {
                        "DE", "FR", "IT", "ES", "NL", "BE", "PT", "AT", "FI", "IE",
                        "GR", "SE", "DK", "PL", "CZ", "HU", "RO", "BG", "HR", "SK",
                        "SI", "LT", "LV", "EE", "CY", "LU", "MT", "GB", "UK",
                        "GERMANY", "FRANCE", "ITALY", "SPAIN", "NETHERLANDS", "BELGIUM",
                        "PORTUGAL", "AUSTRIA", "FINLAND", "IRELAND", "GREECE", "SWEDEN",
                        "DENMARK", "POLAND", "UNITED KINGDOM",
                    }
                    if val_str in eu_countries:
                        reasons.append(f"EU country ({val_str})")

        if reasons:
            df.at[idx, "gdpr_flag"] = True
            df.at[idx, "gdpr_reason"] = "; ".join(reasons[:3])

    return df


def detect_ccpa_records(df: pd.DataFrame) -> pd.DataFrame:
    """Flag records that likely fall under CCPA jurisdiction (California)."""
    df = df.copy()
    df["ccpa_flag"] = False

    for idx in range(len(df)):
        # Check state field
        for col in df.columns:
            if col.lower() in ("state", "province", "region"):
                val = df.at[idx, col]
                if pd.notna(val):
                    val_str = str(val).strip().upper()
                    if val_str in ("CA", "CALIFORNIA"):
                        df.at[idx, "ccpa_flag"] = True
                        break

        # Check phone area code
        if not df.at[idx, "ccpa_flag"]:
            for col in df.columns:
                if "phone" in col.lower():
                    val = df.at[idx, col]
                    if pd.notna(val):
                        digits = "".join(c for c in str(val) if c.isdigit())
                        if len(digits) >= 10:
                            # Get area code (skip country code if present)
                            area = digits[-10:-7]
                            if area in CA_AREA_CODES:
                                df.at[idx, "ccpa_flag"] = True
                                break

    return df


def mask_column(series: pd.Series, method: str = "hash") -> pd.Series:
    """Mask a column's values.

    Methods:
    - hash: SHA-256 hash (irreversible)
    - partial: Show first/last chars only
    - redact: Replace with [REDACTED]
    """
    if method == "hash":
        return series.apply(
            lambda x: hashlib.sha256(str(x).encode()).hexdigest()[:16] if pd.notna(x) else None
        )
    elif method == "partial":
        def partial_mask(val):
            if pd.isna(val):
                return None
            s = str(val)
            if len(s) <= 4:
                return "***"
            return s[:2] + "*" * (len(s) - 4) + s[-2:]
        return series.apply(partial_mask)
    elif method == "redact":
        return series.apply(lambda x: "[REDACTED]" if pd.notna(x) else None)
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
    }


def apply_compliance(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Run compliance scan and apply GDPR/CCPA flags to the dataframe."""
    report = run_compliance_scan(df)
    df = detect_gdpr_records(df)
    df = detect_ccpa_records(df)
    return df, report
