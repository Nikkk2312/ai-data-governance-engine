"""Jurisdiction-based data handling: apply different privacy rules per country or region.

This module maps a record's country (and US state) to the privacy regimes that
may apply, and runs a few column-level checks on a dataset. It reads the data
only. It is not legal advice and cannot show that an organisation complies.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd

from engine.columns import (
    country_columns, date_column, email_columns, is_derived, is_filled, parse_dates,
    person_name_columns, phone_columns, text,
)
from engine.tld_country import country_code
from engine.transforms import state_abbreviation


# Jurisdiction configurations.
# "retention_max_days" is None everywhere: none of these laws sets one fixed
# number of days. They ask that data is kept no longer than its purpose needs.
# Set a number here (or in your own copy) to have check_compliance test
# record ages against your own retention policy.
JURISDICTIONS = {
    "GDPR": {
        "name": "EU General Data Protection Regulation",
        "countries": ["DE", "FR", "IT", "ES", "NL", "BE", "AT", "SE", "NO", "DK", "FI",
                     "PL", "CZ", "PT", "GR", "IE", "RO", "HU", "BG", "HR", "SK", "SI",
                     "LT", "LV", "EE", "LU", "MT", "CY", "GB"],
        "requires_consent": True,
        "right_to_erasure": True,
        "right_to_access": True,
        "data_portability": True,
        "purpose_limitation": True,
        "retention_max_days": None,
        "pii_fields": ["email", "phone", "name", "address", "ip_address"],
        "requires_lawful_basis": True,
    },
    "CCPA": {
        "name": "California Consumer Privacy Act",
        "countries": ["US"],
        "states": ["CA"],
        "requires_consent": False,
        "right_to_erasure": True,
        "right_to_access": True,
        "data_portability": True,
        "opt_out_sale": True,
        "retention_max_days": None,
        "pii_fields": ["email", "phone", "name", "address", "ip_address", "device_id"],
    },
    "PIPEDA": {
        "name": "Canadian Personal Information Protection",
        "countries": ["CA"],
        "requires_consent": True,
        "right_to_access": True,
        "right_to_erasure": True,
        "retention_max_days": None,
        "pii_fields": ["email", "phone", "name", "address"],
    },
    "LGPD": {
        "name": "Brazil Lei Geral de Proteção de Dados",
        "countries": ["BR"],
        "requires_consent": True,
        "right_to_erasure": True,
        "right_to_access": True,
        "data_portability": True,
        "retention_max_days": None,
        "pii_fields": ["email", "phone", "name", "address", "cpf"],
    },
    "POPIA": {
        "name": "South Africa Protection of Personal Information Act",
        "countries": ["ZA"],
        "requires_consent": True,
        "right_to_erasure": True,
        "right_to_access": True,
        "retention_max_days": None,
        "pii_fields": ["email", "phone", "name", "id_number"],
    },
}

_COUNTRY_KEYS = ("country", "country_code", "country_name", "nation", "country/region", "country_region")
_STATE_KEYS = ("state", "state_code", "province", "state_province", "region")
_ADDRESS_COLUMNS = {"address", "street", "street_address", "address1", "address2", "address_line1",
                    "address_line2", "address_line_1", "address_line_2", "mailing_address",
                    "billing_address", "shipping_address", "home_address"}
_CONSENT_WORDS = ("consent", "opt_in", "optin", "lawful_basis", "legal_basis")
_NO_CONSENT_VALUES = {"no", "n", "false", "0", "none", "denied", "declined", "withdrawn", "revoked",
                      "opted_out", "opted out", "opt_out", "unsubscribed", "unknown", "pending"}

CHECK_NOTE = (
    "Column-level check of this dataset only. It does not replace a legal review "
    "and cannot show that an organisation complies."
)


def _find_key(record: dict, exact: tuple, word: str):
    """The record key for a field: a known name first, then any source key holding the word."""
    lowered = {str(k).lower(): k for k in record}
    for name in exact:
        if name in lowered and is_filled(record[lowered[name]]):
            return lowered[name]
    for name in exact:
        if name in lowered:
            return lowered[name]
    for key in record:
        if word in str(key).lower() and not is_derived(key):
            return key
    return None


class JurisdictionManager:
    """Manages jurisdiction-based data handling rules."""

    def __init__(self):
        self.jurisdictions = JURISDICTIONS
        self.overrides: dict[str, dict] = {}

    def detect_jurisdiction(self, record: dict, country_field: str = None, state_field: str = None) -> list[str]:
        """Detect which jurisdictions apply to a record based on country/state.

        The country may be an ISO code ("DE") or a name ("Germany"). The state
        may be a code ("CA") or a name ("California"). ``country_field`` and
        ``state_field`` name the keys to read. When they are left out the
        record is searched for a country and a state key.
        """
        applicable = []

        if country_field is None:
            country_field = _find_key(record, _COUNTRY_KEYS, "country")
        if state_field is None:
            state_field = _find_key(record, _STATE_KEYS, "state")

        country = country_code(record.get(country_field)) if country_field is not None else None
        state = ""
        if state_field is not None and is_filled(record.get(state_field)):
            state = text(state_abbreviation(text(record.get(state_field)))).upper()

        if country:
            for jur_id, config in self.jurisdictions.items():
                if country in config.get("countries", []):
                    if "states" in config:
                        if state in config["states"]:
                            applicable.append(jur_id)
                    else:
                        applicable.append(jur_id)

        return applicable if applicable else ["NONE"]

    def assess_dataframe(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        """Assess jurisdiction for each record and add compliance columns."""
        df = df.copy()

        country_col = self._find_col(df, "country")
        if not country_col:
            df["jurisdiction"] = "UNKNOWN"
            df["requires_consent"] = False
            df["right_to_erasure"] = False
            return df, {"error": "No country column found"}
        state_col = self._find_col(df, "state")

        jurisdictions = []
        consent_required = []
        erasure_right = []
        unknown_country = 0

        countries = df[country_col].tolist()
        states = df[state_col].tolist() if state_col else [None] * len(df)
        for country, state in zip(countries, states):
            if is_filled(country) and country_code(country) is None:
                unknown_country += 1
            jurs = self.detect_jurisdiction({"country": country, "state": state}, "country", "state")
            jurisdictions.append(",".join(jurs))

            # Most restrictive rules apply
            needs_consent = any(
                self.jurisdictions.get(j, {}).get("requires_consent", False)
                for j in jurs if j in self.jurisdictions
            )
            has_erasure = any(
                self.jurisdictions.get(j, {}).get("right_to_erasure", False)
                for j in jurs if j in self.jurisdictions
            )
            consent_required.append(needs_consent)
            erasure_right.append(has_erasure)

        df["jurisdiction"] = pd.Series(jurisdictions, index=df.index, dtype=object)
        df["requires_consent"] = pd.Series(consent_required, index=df.index, dtype=bool)
        df["right_to_erasure"] = pd.Series(erasure_right, index=df.index, dtype=bool)

        # Stats
        jur_counts = pd.Series(jurisdictions, dtype=object).value_counts().to_dict()

        report = {
            "total_records": len(df),
            "jurisdiction_distribution": jur_counts,
            "consent_required_count": sum(consent_required),
            "erasure_right_count": sum(erasure_right),
            "gdpr_records": sum(1 for j in jurisdictions if "GDPR" in j),
            "ccpa_records": sum(1 for j in jurisdictions if "CCPA" in j),
            "country_column_used": country_col,
            "state_column_used": state_col,
            "unrecognised_country_values": unknown_country,
        }

        return df, report

    def get_compliance_requirements(self, jurisdiction: str) -> dict:
        """Get compliance requirements for a specific jurisdiction."""
        config = self.jurisdictions.get(jurisdiction)
        if not config:
            return {"error": f"Unknown jurisdiction: {jurisdiction}"}
        return config

    def get_pii_fields_for_jurisdiction(self, jurisdiction: str) -> list[str]:
        """Get PII fields that need protection under a jurisdiction."""
        config = self.jurisdictions.get(jurisdiction, {})
        return config.get("pii_fields", [])

    def _pii_columns(self, df: pd.DataFrame, pii_type: str) -> list:
        """Source columns that hold one kind of personal data. Company names are not personal data."""
        if pii_type == "email":
            return list(email_columns(df))
        if pii_type == "phone":
            return list(phone_columns(df))
        if pii_type == "name":
            return list(person_name_columns(df))
        if pii_type == "address":
            return [c for c in df.columns if str(c).lower() in _ADDRESS_COLUMNS]
        return [c for c in df.columns if str(c).lower() == pii_type]

    def check_compliance(self, df: pd.DataFrame, jurisdiction: str) -> dict:
        """Run column-level checks for one jurisdiction on the records it covers.

        - Where the regime needs consent or another lawful basis, records with
          personal data must have a value in a consent column.
        - Where ``retention_max_days`` is set, records older than that are listed.

        Holding personal data is not an issue in itself. The result is a data
        check, not a legal finding.
        """
        config = self.jurisdictions.get(jurisdiction)
        if not config:
            return {"error": f"Unknown jurisdiction: {jurisdiction}"}

        issues = []

        # Which rows fall under this jurisdiction
        country_col = self._find_col(df, "country")
        if country_col:
            state_col = self._find_col(df, "state")
            countries = df[country_col].tolist()
            states = df[state_col].tolist() if state_col else [None] * len(df)
            in_scope = [
                jurisdiction in self.detect_jurisdiction({"country": c, "state": s}, "country", "state")
                for c, s in zip(countries, states)
            ]
            scope_note = f"Rows whose {country_col} falls under {jurisdiction}"
        else:
            in_scope = [True] * len(df)
            scope_note = "No country column found, so every row was checked"
        scope = pd.Series(in_scope, index=df.index, dtype=bool).to_numpy()
        scoped = df[scope]

        # Personal data held for those rows
        pii_columns = []
        for pii in config.get("pii_fields", []):
            for col in self._pii_columns(df, pii):
                if col not in pii_columns and scoped[col].map(is_filled).any():
                    pii_columns.append(col)
        has_pii = (
            scoped[pii_columns].apply(lambda column: column.map(is_filled)).any(axis=1).to_numpy()
            if pii_columns else pd.Series(False, index=scoped.index).to_numpy()
        )
        pii_rows = int(has_pii.sum())

        # Consent / lawful basis
        consent_col = next(
            (c for c in df.columns if any(w in str(c).lower() for w in _CONSENT_WORDS)), None)
        if config.get("requires_consent") and pii_rows > 0:
            if consent_col is None:
                issues.append({
                    "field": "consent",
                    "issue": f"{pii_rows} records hold personal data and the dataset has no consent "
                             f"or lawful-basis column",
                    "severity": "high",
                    "recommendation": f"Record the basis for processing for each {jurisdiction} record",
                })
            else:
                given = scoped[consent_col].map(
                    lambda v: is_filled(v) and v is not False and text(v).lower() not in _NO_CONSENT_VALUES
                ).to_numpy(dtype=bool)
                missing = int((has_pii & ~given).sum())
                if missing > 0:
                    issues.append({
                        "field": consent_col,
                        "issue": f"{missing} of {pii_rows} records with personal data have no consent "
                                 f"recorded in {consent_col}",
                        "severity": "high",
                        "recommendation": f"Get or record consent for these records under {jurisdiction}",
                    })

        # Retention: only when a limit has been configured for this jurisdiction
        max_days = config.get("retention_max_days")
        if max_days:
            age_col = date_column(df)
            if age_col:
                cutoff = pd.Timestamp(datetime.now() - timedelta(days=max_days))
                too_old = int((parse_dates(scoped[age_col]) < cutoff).fillna(False).sum())
                if too_old > 0:
                    issues.append({
                        "field": age_col,
                        "issue": f"{too_old} records are older than the configured retention "
                                 f"limit of {max_days} days",
                        "severity": "medium",
                        "recommendation": "Review these records against your retention policy",
                    })

        return {
            "jurisdiction": jurisdiction,
            "compliant": len(issues) == 0,
            "issues": issues,
            "requirements": {
                "consent_required": config.get("requires_consent", False),
                "right_to_erasure": config.get("right_to_erasure", False),
                "data_portability": config.get("data_portability", False),
            },
            "records_in_scope": int(scope.sum()),
            "records_with_personal_data": pii_rows,
            "personal_data_columns": [str(c) for c in pii_columns],
            "consent_column": consent_col,
            "scope": scope_note,
            "note": CHECK_NOTE,
        }

    def list_jurisdictions(self) -> list[dict]:
        """List all supported jurisdictions."""
        return [
            {
                "id": jur_id,
                "name": config["name"],
                "countries": config.get("countries", []),
                "requires_consent": config.get("requires_consent", False),
            }
            for jur_id, config in self.jurisdictions.items()
        ]

    def _find_col(self, df: pd.DataFrame, keyword: str) -> str | None:
        """The source column for "country" or "state" (any case, with or without a prefix)."""
        keyword = str(keyword).lower()
        if keyword == "country":
            found = country_columns(df)
            if found:
                return found[0]
        exact = _STATE_KEYS if keyword == "state" else (keyword,)
        by_name = {str(c).lower(): c for c in df.columns}
        for name in exact:
            if name in by_name:
                return by_name[name]
        for col in df.columns:
            if keyword in str(col).lower() and not is_derived(col):
                return col
        return None
