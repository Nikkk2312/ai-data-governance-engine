"""Do-Not-Call (DNC) list: keep a list of numbers and scrub phone columns against it.

Only numbers added or imported into this list are checked. The registry names
in ``DNC_REGISTRIES`` are labels: this module holds no registry data and makes
no lookup against any national register, so results that mention a registry
are marked ``"simulated": True``.

Numbers are compared without guessing a country. A number written with "+" is
read as international. A number without "+" has an unknown country, so it
matches a stored number whose digits are the same with or without the country
code. Pass ``default_region`` (for example "US") to read such numbers as local
to one country instead.
"""

from __future__ import annotations

import re
from datetime import datetime

import pandas as pd
import phonenumbers

from engine.columns import is_filled, phone_columns, text

REGISTRY_NOTE = (
    "Registry names are labels only. No national register is downloaded or "
    "queried. Only numbers added or imported into this list are checked."
)

# Known DNC registries (names only, see the module docstring)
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

_MIN_DIGITS = 7


class DNCManager:
    """Manages a Do-Not-Call list and phone number scrubbing."""

    def __init__(self, default_region: str | None = None):
        self.default_region = default_region.upper() if default_region else None
        self.dnc_numbers: dict[str, dict] = {}  # normalized phone -> {registry, added_at, reason}
        self.internal_dnc: set[str] = set()  # internally suppressed numbers
        self.scrub_history: list[dict] = []
        self.registries_active: set[str] = set()
        # Lookup tables, all pointing at keys of ``dnc_numbers``
        self._by_full: dict[str, str] = {}      # country code + national digits
        self._by_national: dict[str, str] = {}  # national digits of international numbers
        self._by_local: dict[str, str] = {}     # digits of numbers with no known country

    def _parse(self, phone) -> dict | None:
        """Read a phone value. Returns None when it is not a phone number.

        The result has "key" (the stored spelling), "full" and "national"
        digits for international numbers, or "local" digits when the country
        is not known.
        """
        raw = text(phone)
        if re.fullmatch(r"\+?\d+\.0", raw):
            raw = raw[:-2]  # a number column read as float: "4155550101.0"
        digits = re.sub(r"\D", "", raw)
        if len(digits) < _MIN_DIGITS:
            return None

        international = raw.startswith("+")
        if raw.startswith("00") and not international:
            international, digits = True, digits[2:]

        if international or self.default_region:
            try:
                parsed = phonenumbers.parse("+" + digits if international else raw, self.default_region)
                if phonenumbers.is_possible_number(parsed):
                    national = str(parsed.national_number)
                    full = f"{parsed.country_code}{national}"
                    return {"key": "+" + full, "full": full, "national": national}
            except phonenumbers.NumberParseException:
                pass
            if international:
                return {"key": "+" + digits, "full": digits, "national": ""}

        local = digits.lstrip("0")
        if len(local) < _MIN_DIGITS:
            return None
        return {"key": local, "local": local}

    def _find(self, parsed: dict | None) -> str | None:
        """Key of the stored number that is the same phone as ``parsed``, if any."""
        if not parsed:
            return None
        if parsed["key"] in self.dnc_numbers:
            return parsed["key"]
        if "full" in parsed:
            # International against international must agree on the country code.
            return (self._by_full.get(parsed["full"])
                    or self._by_local.get(parsed["full"])
                    or (self._by_local.get(parsed["national"]) if parsed["national"] else None))
        local = parsed["local"]
        return self._by_local.get(local) or self._by_full.get(local) or self._by_national.get(local)

    def _store(self, parsed: dict, original, registry: str, reason: str) -> None:
        key = parsed["key"]
        self.dnc_numbers[key] = {
            "phone": key,
            "original": original if isinstance(original, str) else text(original),
            "registry": registry,
            "reason": reason,
            "added_at": datetime.now().isoformat(),
        }
        if "full" in parsed:
            self._by_full[parsed["full"]] = key
            if parsed["national"]:
                self._by_national.setdefault(parsed["national"], key)
        else:
            self._by_local[parsed["local"]] = key
        if registry == "internal":
            self.internal_dnc.add(key)

    def _forget(self, key: str) -> None:
        self.dnc_numbers.pop(key, None)
        self.internal_dnc.discard(key)
        for table in (self._by_full, self._by_national, self._by_local):
            for digits in [d for d, k in table.items() if k == key]:
                del table[digits]

    def add_number(self, phone: str, registry: str = "internal",
                   reason: str = "manual_add") -> dict:
        """Add a phone number to the DNC list.

        A value that is not a phone number (blank, "n/a", fewer than 7
        digits) is not stored: the result has "added": False and an "error".
        """
        parsed = self._parse(phone)
        if not parsed:
            return {"added": False, "phone": "", "registry": registry, "error": "Not a phone number"}
        existing = self._find(parsed)
        if existing and existing != parsed["key"]:
            self._forget(existing)
        self._store(parsed, phone, registry, reason)
        return {"added": True, "phone": parsed["key"], "registry": registry}

    def remove_number(self, phone: str) -> dict:
        """Remove a number from the internal DNC list (other lists cannot be edited here)."""
        key = self._find(self._parse(phone))
        if key:
            entry = self.dnc_numbers[key]
            if entry["registry"] == "internal":
                self._forget(key)
                return {"removed": True, "phone": key}
            return {"error": "Cannot remove from external registry", "registry": entry["registry"]}
        return {"error": "Number not found"}

    def bulk_import(self, numbers: list[str], registry: str = "internal",
                    reason: str = "bulk_import") -> dict:
        """Import a list of DNC numbers. Values that are not phone numbers are skipped."""
        added = 0
        skipped = 0
        for phone in numbers or []:
            parsed = self._parse(phone)
            if not parsed:
                skipped += 1
                continue
            if self._find(parsed) is None:
                self._store(parsed, phone, registry, reason)
                added += 1
        return {"imported": added, "skipped_invalid": skipped, "total_dnc": len(self.dnc_numbers)}

    def check_number(self, phone: str) -> dict:
        """Check if a phone number is on the DNC list. A blank value is never on it."""
        parsed = self._parse(phone)
        key = self._find(parsed)
        if key:
            entry = self.dnc_numbers[key]
            return {
                "is_dnc": True,
                "phone": parsed["key"],
                "registry": entry["registry"],
                "reason": entry["reason"],
                "added_at": entry["added_at"],
            }
        return {"is_dnc": False, "phone": parsed["key"] if parsed else ""}

    def scrub_dataframe(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        """Flag rows whose phone is on the DNC list. Every phone column is checked."""
        df = df.copy()

        phone_cols = phone_columns(df)
        if not phone_cols:
            return df, {"error": "No phone column found"}

        dnc_flags = []
        dnc_registries = []

        for values in zip(*(df[col] for col in phone_cols)):
            flagged, registry = False, ""
            for value in values:
                if not is_filled(value):
                    continue
                result = self.check_number(value)
                if result["is_dnc"]:
                    flagged, registry = True, result.get("registry", "")
                    break
            dnc_flags.append(flagged)
            dnc_registries.append(registry)

        df["is_dnc"] = dnc_flags
        df["dnc_registry"] = dnc_registries

        flagged = sum(dnc_flags)
        scrub_record = {
            "timestamp": datetime.now().isoformat(),
            "total_checked": len(df),
            "dnc_found": flagged,
            "clean": len(df) - flagged,
            "phone_columns_checked": [str(c) for c in phone_cols],
        }
        self.scrub_history.append(scrub_record)

        return df, scrub_record

    def filter_dnc(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        """Remove DNC numbers from DataFrame. Without a phone column nothing is removed."""
        if "is_dnc" not in df.columns:
            df, scrub = self.scrub_dataframe(df)
            if "is_dnc" not in df.columns:
                return df, {"before": len(df), "after": len(df), "removed": 0,
                            "error": scrub.get("error", "No phone column found")}

        before = len(df)
        on_list = df["is_dnc"].map(lambda v: is_filled(v) and str(v).strip().lower() in ("true", "1", "yes"))
        df_filtered = df[~on_list.to_numpy()].copy()

        return df_filtered, {
            "before": before,
            "after": len(df_filtered),
            "removed": before - len(df_filtered),
        }

    def get_registries(self) -> dict:
        """List the registry names. They are labels: none of them is connected."""
        return {
            "available_registries": DNC_REGISTRIES,
            "active_registries": list(self.registries_active),
            "total_numbers": len(self.dnc_numbers),
            "simulated": True,
            "note": REGISTRY_NOTE,
        }

    def activate_registry(self, registry_id: str) -> dict:
        """Mark a registry name as active.

        Simulated: this only records the name. No register is fetched, so
        checks still cover only the numbers stored in this list.
        """
        if registry_id not in DNC_REGISTRIES:
            return {"error": f"Unknown registry: {registry_id}"}
        self.registries_active.add(registry_id)
        return {
            "activated": registry_id,
            "active": list(self.registries_active),
            "simulated": True,
            "note": REGISTRY_NOTE,
        }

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
        """The stored spelling of a phone number, or "" when it is not one."""
        parsed = self._parse(phone)
        return parsed["key"] if parsed else ""

    def _count_by_registry(self) -> dict:
        counts = {}
        for entry in self.dnc_numbers.values():
            reg = entry["registry"]
            counts[reg] = counts.get(reg, 0) + 1
        return counts
