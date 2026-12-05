"""Territory management: define, update, and bulk-transfer sales territories.

A territory matches a record only when every one of its criteria holds.
Criteria that cannot be evaluated (no criteria at all, a field the record does
not have, an unknown operator) match nothing and are listed as errors.
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd

from engine.columns import is_filled, text


def _key(value) -> str:
    """A cell as lower-case text for comparing. 5 and 5.0 give the same key; empty gives ""."""
    key = text(value).lower()
    if key.endswith(".0") and key[:-2].lstrip("-").isdigit():
        key = key[:-2]
    return key


def _number(value) -> float | None:
    """The value as a number, or None when it is missing or not a number."""
    if not is_filled(value) or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if number != number else number


def _operator(rule: dict) -> str:
    """The operator of a dict rule. With none given, "min" or "max" means a range, else "in"."""
    if rule.get("operator"):
        return str(rule["operator"]).lower()
    return "range" if ("min" in rule or "max" in rule) else "in"


class TerritoryDefinition:
    """A named territory with assignment criteria.

    Criteria forms, per field:
    - ``"US"``: the field equals this value (text compared without case)
    - ``["US", "CA"]``: the field is one of these values
    - ``{"operator": "in", "values": [...]}``: same as a list
    - ``{"operator": "equals", "value": "US"}``
    - ``{"operator": "contains", "value": "tech"}``
    - ``{"operator": "range", "min": 10, "max": 500}`` (either bound may be left out)
    """

    def __init__(self, name: str, owner: str, criteria: dict):
        self.name = name
        self.owner = owner
        self.criteria = criteria
        self.created_at = datetime.now().isoformat()
        self.record_count = 0

    def criteria_errors(self) -> list[str]:
        """Problems that stop these criteria from ever matching."""
        if not isinstance(self.criteria, dict) or not self.criteria:
            return ["No criteria given: this territory matches no record"]
        errors = []
        for field, rule in self.criteria.items():
            if isinstance(rule, dict):
                operator = _operator(rule)
                if operator not in ("in", "equals", "==", "contains", "range"):
                    errors.append(f"Unknown operator '{operator}' on field '{field}'")
                elif operator == "in" and not isinstance(rule.get("values", rule.get("value")), (list, tuple, set)):
                    errors.append(f"Operator 'in' on field '{field}' needs a list under 'values'")
                elif operator in ("equals", "==", "contains") and not is_filled(rule.get("value")):
                    errors.append(f"Operator '{operator}' on field '{field}' needs a 'value'")
                elif operator == "range" and _number(rule.get("min")) is None and _number(rule.get("max")) is None:
                    errors.append(f"Operator 'range' on field '{field}' needs 'min' or 'max'")
            elif isinstance(rule, (list, tuple, set)):
                if not rule:
                    errors.append(f"Empty value list on field '{field}'")
            elif not is_filled(rule):
                errors.append(f"No value given for field '{field}'")
        return errors

    def matches(self, record: dict) -> bool:
        """Check if a record belongs to this territory."""
        if self.criteria_errors():
            return False

        for field, rule in self.criteria.items():
            raw = record.get(field)
            if not is_filled(raw):
                return False  # a missing value satisfies no rule
            value = _key(raw)

            if isinstance(rule, (list, tuple, set)):
                if value not in [_key(v) for v in rule]:
                    return False
            elif isinstance(rule, dict):
                operator = _operator(rule)
                if operator == "in":
                    if value not in [_key(v) for v in rule.get("values", rule.get("value"))]:
                        return False
                elif operator in ("equals", "=="):
                    if value != _key(rule.get("value")):
                        return False
                elif operator == "contains":
                    if _key(rule.get("value")) not in value:
                        return False
                elif operator == "range":
                    number = _number(raw)
                    if number is None:
                        return False
                    low, high = _number(rule.get("min")), _number(rule.get("max"))
                    if (low is not None and number < low) or (high is not None and number > high):
                        return False
            else:
                # A plain value: the field must equal it
                if value != _key(rule):
                    return False

        return True

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "owner": self.owner,
            "criteria": self.criteria,
            "created_at": self.created_at,
            "record_count": self.record_count,
            "criteria_errors": self.criteria_errors(),
        }


class TerritoryManager:
    """Manages territory definitions and assignments."""

    def __init__(self):
        self.territories: list[TerritoryDefinition] = []
        self.transfer_log: list[dict] = []

    def add_territory(self, name: str, owner: str, criteria: dict) -> TerritoryDefinition:
        """Add a territory. A territory with the same name is replaced, not added twice."""
        territory = TerritoryDefinition(name, owner, criteria)
        for position, existing in enumerate(self.territories):
            if existing.name == name:
                self.territories[position] = territory
                return territory
        self.territories.append(territory)
        return territory

    def remove_territory(self, name: str) -> bool:
        before = len(self.territories)
        self.territories = [t for t in self.territories if t.name != name]
        return len(self.territories) < before

    def assign_territories(self, df: pd.DataFrame) -> pd.DataFrame:
        """Assign records to territories. The first territory that matches wins."""
        df = df.copy()
        names = ["Unassigned"] * len(df)
        owners = ["Unassigned"] * len(df)
        for territory in self.territories:
            territory.record_count = 0

        usable = [t for t in self.territories if not t.criteria_errors()]
        if usable:
            for position, record in enumerate(df.to_dict(orient="records")):
                for territory in usable:
                    if territory.matches(record):
                        names[position] = territory.name
                        owners[position] = territory.owner
                        territory.record_count += 1
                        break

        df["territory"] = pd.Series(names, index=df.index, dtype=object)
        df["territory_owner"] = pd.Series(owners, index=df.index, dtype=object)
        return df

    def bulk_transfer(self, df: pd.DataFrame, from_owner: str,
                      to_owner: str, condition: dict = None) -> tuple[pd.DataFrame, int]:
        """Transfer records from one owner to another.

        With a ``condition`` only the matching records move. A condition on a
        column the data does not have moves nothing, and the transfer log entry
        says why under ``error``.
        """
        df = df.copy()
        if "territory_owner" not in df.columns:
            return df, 0

        mask = (df["territory_owner"] == from_owner).fillna(False).to_numpy(dtype=bool)
        error = None
        if condition:
            if not isinstance(condition, dict):
                error = "Condition must be a dict of column -> value"
            else:
                missing = [str(field) for field in condition if field not in df.columns]
                if missing:
                    error = f"Condition column(s) not found: {', '.join(missing)}"
            if error:
                mask = mask & False
            else:
                for field, value in condition.items():
                    wanted = [_key(v) for v in value] if isinstance(value, (list, tuple, set)) else [_key(value)]
                    wanted = [w for w in wanted if w]
                    mask = mask & df[field].map(_key).isin(wanted).to_numpy(dtype=bool)

        affected = int(mask.sum())
        if affected:
            df["territory_owner"] = df["territory_owner"].astype(object)
            df.loc[mask, "territory_owner"] = to_owner

        entry = {
            "timestamp": datetime.now().isoformat(),
            "from": from_owner,
            "to": to_owner,
            "records_transferred": affected,
            "condition": condition,
        }
        if error:
            entry["error"] = error
        self.transfer_log.append(entry)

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
            "criteria_errors": {t.name: t.criteria_errors() for t in self.territories if t.criteria_errors()},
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
