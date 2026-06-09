"""Territory management — define, update, and bulk-transfer sales territories."""

from __future__ import annotations

from datetime import datetime

import pandas as pd


class TerritoryDefinition:
    """A named territory with assignment criteria."""

    def __init__(self, name: str, owner: str, criteria: dict):
        self.name = name
        self.owner = owner
        self.criteria = criteria  # {field: [values]} or {field: {"operator": "range", "min": X, "max": Y}}
        self.created_at = datetime.now().isoformat()
        self.record_count = 0

    def matches(self, record: dict) -> bool:
        """Check if a record belongs to this territory."""
        for field, rule in self.criteria.items():
            value = str(record.get(field, "")).strip().lower()

            if isinstance(rule, list):
                # List of acceptable values
                if value not in [str(v).lower() for v in rule]:
                    return False
            elif isinstance(rule, dict):
                operator = rule.get("operator", "in")
                if operator == "range":
                    try:
                        num_val = float(record.get(field, 0))
                        if num_val < rule.get("min", 0) or num_val > rule.get("max", float("inf")):
                            return False
                    except (ValueError, TypeError):
                        return False
                elif operator == "contains":
                    if rule.get("value", "").lower() not in value:
                        return False

        return True

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "owner": self.owner,
            "criteria": self.criteria,
            "created_at": self.created_at,
            "record_count": self.record_count,
        }


class TerritoryManager:
    """Manages territory definitions and assignments."""

    def __init__(self):
        self.territories: list[TerritoryDefinition] = []
        self.transfer_log: list[dict] = []

    def add_territory(self, name: str, owner: str, criteria: dict) -> TerritoryDefinition:
        territory = TerritoryDefinition(name, owner, criteria)
        self.territories.append(territory)
        return territory

    def remove_territory(self, name: str) -> bool:
        before = len(self.territories)
        self.territories = [t for t in self.territories if t.name != name]
        return len(self.territories) < before

    def assign_territories(self, df: pd.DataFrame) -> pd.DataFrame:
        """Assign records to territories."""
        df = df.copy()
        df["territory"] = "Unassigned"
        df["territory_owner"] = "Unassigned"

        for _, row in df.iterrows():
            record = row.to_dict()
            for territory in self.territories:
                if territory.matches(record):
                    df.loc[row.name, "territory"] = territory.name
                    df.loc[row.name, "territory_owner"] = territory.owner
                    territory.record_count += 1
                    break

        return df

    def bulk_transfer(self, df: pd.DataFrame, from_owner: str,
                      to_owner: str, condition: dict = None) -> tuple[pd.DataFrame, int]:
        """Transfer records from one owner to another."""
        df = df.copy()
        if "territory_owner" not in df.columns:
            return df, 0

        mask = df["territory_owner"] == from_owner
        if condition:
            for field, value in condition.items():
                if field in df.columns:
                    mask &= df[field].astype(str).str.lower() == str(value).lower()

        affected = int(mask.sum())
        df.loc[mask, "territory_owner"] = to_owner

        self.transfer_log.append({
            "timestamp": datetime.now().isoformat(),
            "from": from_owner,
            "to": to_owner,
            "records_transferred": affected,
            "condition": condition,
        })

        return df, affected

    def get_distribution(self, df: pd.DataFrame) -> dict:
        """Get territory distribution stats."""
        if "territory" not in df.columns:
            return {"error": "No territories assigned"}

        by_territory = df["territory"].value_counts().to_dict()
        by_owner = df["territory_owner"].value_counts().to_dict() if "territory_owner" in df.columns else {}

        return {
            "by_territory": by_territory,
            "by_owner": by_owner,
            "unassigned": int((df["territory"] == "Unassigned").sum()),
            "total_territories": len(self.territories),
            "balance_score": self._compute_balance(by_owner),
        }

    def _compute_balance(self, by_owner: dict) -> float:
        """Compute how balanced the distribution is (0=unbalanced, 1=perfect)."""
        owners = {k: v for k, v in by_owner.items() if k != "Unassigned"}
        if len(owners) < 2:
            return 1.0
        values = list(owners.values())
        avg = sum(values) / len(values)
        if avg == 0:
            return 1.0
        variance = sum((v - avg) ** 2 for v in values) / len(values)
        cv = (variance ** 0.5) / avg  # coefficient of variation
        return round(max(0, 1 - cv), 3)

    def list_territories(self) -> list[dict]:
        return [t.to_dict() for t in self.territories]

    def get_transfer_log(self) -> list[dict]:
        return self.transfer_log
