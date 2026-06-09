"""Jurisdiction-based data handling — apply different privacy rules per country/region."""

from __future__ import annotations

from datetime import datetime

import pandas as pd


# Jurisdiction configurations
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
        "retention_max_days": 730,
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


class JurisdictionManager:
    """Manages jurisdiction-based data handling rules."""

    def __init__(self):
        self.jurisdictions = JURISDICTIONS
        self.overrides: dict[str, dict] = {}

    def detect_jurisdiction(self, record: dict) -> list[str]:
        """Detect which jurisdictions apply to a record based on country/state."""
        applicable = []

        country = str(record.get("country", record.get("country_code", ""))).upper().strip()
        state = str(record.get("state", record.get("state_code", ""))).upper().strip()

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

        jurisdictions = []
        consent_required = []
        erasure_right = []

        for _, row in df.iterrows():
            record = row.to_dict()
            jurs = self.detect_jurisdiction(record)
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

        df["jurisdiction"] = jurisdictions
        df["requires_consent"] = consent_required
        df["right_to_erasure"] = erasure_right

        # Stats
        jur_counts = pd.Series(jurisdictions).value_counts().to_dict()

        report = {
            "total_records": len(df),
            "jurisdiction_distribution": jur_counts,
            "consent_required_count": sum(consent_required),
            "erasure_right_count": sum(erasure_right),
            "gdpr_records": sum(1 for j in jurisdictions if "GDPR" in j),
            "ccpa_records": sum(1 for j in jurisdictions if "CCPA" in j),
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

    def check_compliance(self, df: pd.DataFrame, jurisdiction: str) -> dict:
        """Check if data handling complies with a specific jurisdiction."""
        config = self.jurisdictions.get(jurisdiction)
        if not config:
            return {"error": f"Unknown jurisdiction: {jurisdiction}"}

        issues = []
        pii_fields = config.get("pii_fields", [])

        # Check for unprotected PII
        for pii in pii_fields:
            matching_cols = [c for c in df.columns if pii in c.lower()]
            for col in matching_cols:
                non_null = df[col].notna().sum()
                if non_null > 0:
                    issues.append({
                        "field": col,
                        "issue": f"Contains {non_null} PII values ({pii} type)",
                        "severity": "high" if config.get("requires_consent") else "medium",
                        "recommendation": f"Ensure consent for {col} under {jurisdiction}",
                    })

        # Check retention
        max_days = config.get("retention_max_days")
        if max_days:
            date_cols = [c for c in df.columns if any(k in c.lower() for k in ["date", "created", "updated"])]
            if date_cols:
                issues.append({
                    "field": "retention",
                    "issue": f"{jurisdiction} limits retention to {max_days} days",
                    "severity": "medium",
                    "recommendation": "Implement automated data retention policy",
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
        for col in df.columns:
            if keyword in col.lower():
                return col
        return None
