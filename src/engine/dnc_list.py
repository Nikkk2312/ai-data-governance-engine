"""Do-Not-Call (DNC) list management — scrub against global registries."""

from __future__ import annotations

from datetime import datetime

import pandas as pd


# Known DNC registries
DNC_REGISTRIES = {
    "us_national": {"name": "US National Do Not Call", "country": "US"},
    "us_state": {"name": "US State DNC Lists", "country": "US"},
    "uk_tps": {"name": "UK Telephone Preference Service", "country": "UK"},
    "uk_ctps": {"name": "UK Corporate TPS", "country": "UK"},
    "canada_dncl": {"name": "Canada National DNCL", "country": "CA"},
    "australia_dncr": {"name": "Australia Do Not Call Register", "country": "AU"},
    "india_ndnc": {"name": "India National DNC Registry", "country": "IN"},
    "eu_robinson": {"name": "EU Robinson Lists", "country": "EU"},
    "germany_robinson": {"name": "Germany Robinson List", "country": "DE"},
    "france_bloctel": {"name": "France Bloctel", "country": "FR"},
    "spain_robinson": {"name": "Spain Lista Robinson", "country": "ES"},
    "italy_registro": {"name": "Italy Registro Opposizioni", "country": "IT"},
    "brazil_procon": {"name": "Brazil PROCON Block List", "country": "BR"},
    "south_africa_dma": {"name": "South Africa DMA DNC", "country": "ZA"},
    "singapore_dnc": {"name": "Singapore DNC Registry", "country": "SG"},
}


class DNCManager:
    """Manages Do-Not-Call lists and phone number scrubbing."""

    def __init__(self):
        self.dnc_numbers: dict[str, dict] = {}  # phone -> {registry, added_at, reason}
        self.internal_dnc: set[str] = set()  # internally suppressed numbers
        self.scrub_history: list[dict] = []
        self.registries_active: set[str] = set()

    def add_number(self, phone: str, registry: str = "internal",
                   reason: str = "manual_add") -> dict:
        """Add a phone number to the DNC list."""
        normalized = self._normalize_phone(phone)
        self.dnc_numbers[normalized] = {
            "phone": normalized,
            "original": phone,
            "registry": registry,
            "reason": reason,
            "added_at": datetime.now().isoformat(),
        }
        if registry == "internal":
            self.internal_dnc.add(normalized)
        return {"added": True, "phone": normalized, "registry": registry}

    def remove_number(self, phone: str) -> dict:
        """Remove a number from internal DNC (cannot remove from external registries)."""
        normalized = self._normalize_phone(phone)
        if normalized in self.dnc_numbers:
            entry = self.dnc_numbers[normalized]
            if entry["registry"] == "internal":
                del self.dnc_numbers[normalized]
                self.internal_dnc.discard(normalized)
                return {"removed": True, "phone": normalized}
            return {"error": "Cannot remove from external registry", "registry": entry["registry"]}
        return {"error": "Number not found"}

    def bulk_import(self, numbers: list[str], registry: str = "internal",
                    reason: str = "bulk_import") -> dict:
        """Import a list of DNC numbers."""
        added = 0
        for phone in numbers:
            normalized = self._normalize_phone(phone)
            if normalized and normalized not in self.dnc_numbers:
                self.dnc_numbers[normalized] = {
                    "phone": normalized,
                    "original": phone,
                    "registry": registry,
                    "reason": reason,
                    "added_at": datetime.now().isoformat(),
                }
                added += 1
        return {"imported": added, "total_dnc": len(self.dnc_numbers)}

    def check_number(self, phone: str) -> dict:
        """Check if a phone number is on the DNC list."""
        normalized = self._normalize_phone(phone)
        if normalized in self.dnc_numbers:
            entry = self.dnc_numbers[normalized]
            return {
                "is_dnc": True,
                "phone": normalized,
                "registry": entry["registry"],
                "reason": entry["reason"],
                "added_at": entry["added_at"],
            }
        return {"is_dnc": False, "phone": normalized}

    def scrub_dataframe(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        """Scrub a DataFrame against DNC lists."""
        df = df.copy()

        phone_col = None
        for col in df.columns:
            if any(x in col.lower() for x in ["phone", "mobile", "cell", "tel"]):
                phone_col = col
                break

        if not phone_col:
            return df, {"error": "No phone column found"}

        dnc_flags = []
        dnc_registries = []

        for _, row in df.iterrows():
            phone = str(row.get(phone_col, ""))
            result = self.check_number(phone)
            dnc_flags.append(result["is_dnc"])
            dnc_registries.append(result.get("registry", ""))

        df["is_dnc"] = dnc_flags
        df["dnc_registry"] = dnc_registries

        flagged = sum(dnc_flags)
        scrub_record = {
            "timestamp": datetime.now().isoformat(),
            "total_checked": len(df),
            "dnc_found": flagged,
            "clean": len(df) - flagged,
        }
        self.scrub_history.append(scrub_record)

        return df, scrub_record

    def filter_dnc(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        """Remove DNC numbers from DataFrame."""
        if "is_dnc" not in df.columns:
            df, _ = self.scrub_dataframe(df)

        before = len(df)
        df_filtered = df[~df["is_dnc"]].copy()

        return df_filtered, {
            "before": before,
            "after": len(df_filtered),
            "removed": before - len(df_filtered),
        }

    def get_registries(self) -> dict:
        """Get available DNC registries."""
        return {
            "available_registries": DNC_REGISTRIES,
            "active_registries": list(self.registries_active),
            "total_numbers": len(self.dnc_numbers),
        }

    def activate_registry(self, registry_id: str) -> dict:
        """Activate a DNC registry for checking."""
        if registry_id not in DNC_REGISTRIES:
            return {"error": f"Unknown registry: {registry_id}"}
        self.registries_active.add(registry_id)
        return {"activated": registry_id, "active": list(self.registries_active)}

    def get_stats(self) -> dict:
        return {
            "total_dnc_numbers": len(self.dnc_numbers),
            "internal_numbers": len(self.internal_dnc),
            "external_numbers": len(self.dnc_numbers) - len(self.internal_dnc),
            "active_registries": len(self.registries_active),
            "total_scrubs": len(self.scrub_history),
            "by_registry": self._count_by_registry(),
        }

    def get_scrub_history(self, limit: int = 20) -> list[dict]:
        return self.scrub_history[-limit:]

    def _normalize_phone(self, phone: str) -> str:
        """Normalize phone number for comparison."""
        if not phone:
            return ""
        import re
        digits = re.sub(r'[^\d+]', '', str(phone))
        # Remove leading country code variations
        if digits.startswith('+1') and len(digits) == 12:
            return digits
        if digits.startswith('1') and len(digits) == 11:
            return '+' + digits
        if len(digits) == 10:
            return '+1' + digits
        return digits

    def _count_by_registry(self) -> dict:
        counts = {}
        for entry in self.dnc_numbers.values():
            reg = entry["registry"]
            counts[reg] = counts.get(reg, 0) + 1
        return counts
