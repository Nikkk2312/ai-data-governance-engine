"""Lead routing engine: rule-based, territory-based and round-robin assignment.

A rule only matches when every one of its conditions can be read and is met.
A rule with no conditions, an unknown operator, or a condition on a column the
data does not have matches no record. Such rules are listed under
``rule_errors`` in the routing stats.
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd

from engine.columns import is_filled, text

OPERATORS = ("equals", "not_equals", "contains", "greater_than", "less_than", "in")


def _key(value) -> str:
    """A value as text for comparison: lower case, "5.0" reads as "5", missing reads as ""."""
    if not is_filled(value):
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return text(value).lower()


def _number(value) -> float | None:
    """A value as a number, or None when it is missing or not a number. NaN is missing."""
    if isinstance(value, bool) or not is_filled(value):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if number != number else number


def _options(value) -> set[str]:
    """Allowed values for "in": a list, or a comma-separated string."""
    if isinstance(value, (list, tuple, set)):
        items = value
    else:
        items = text(value).split(",")
    return {_key(item) for item in items if is_filled(item)}


class RoutingRule:
    """A single routing rule that assigns leads to an owner."""

    def __init__(self, name: str, owner: str, conditions: list[dict] = None,
                 priority: int = 0):
        self.name = name
        self.owner = owner  # rep name or ID
        self.conditions = conditions or []  # [{field, operator, value}]
        self.priority = priority
        self.assigned_count = 0

    def errors(self, columns=None) -> list[str]:
        """Why this rule can match nothing: no conditions, unknown operators, missing columns."""
        if not self.conditions:
            return ["The rule has no conditions, so it matches no record."]
        problems = []
        for cond in self.conditions:
            field = cond.get("field") if isinstance(cond, dict) else None
            operator = cond.get("operator", "equals") if isinstance(cond, dict) else None
            if not field:
                problems.append("A condition names no field.")
            elif columns is not None and field not in columns:
                problems.append(f"Column '{field}' is not in the data.")
            if operator not in OPERATORS:
                problems.append(f"Unknown operator '{operator}'. Options: {', '.join(OPERATORS)}.")
        return problems

    def matches(self, record: dict) -> bool:
        """Check if a record matches this rule's conditions.

        Every condition must hold. A missing value (None, NaN, blank) or a
        field the record does not have meets no condition, and neither does an
        unknown operator.
        """
        if not self.conditions:
            return False

        for cond in self.conditions:
            if not isinstance(cond, dict):
                return False
            field = cond.get("field", "")
            operator = cond.get("operator", "equals")
            value = cond.get("value", "")

            if field not in record or operator not in OPERATORS:
                return False

            raw = record.get(field)
            if not is_filled(raw):
                return False
            record_value = _key(raw)

            if operator == "equals":
                if record_value != _key(value):
                    return False
            elif operator == "not_equals":
                if record_value == _key(value):
                    return False
            elif operator == "contains":
                if not is_filled(value) or _key(value) not in record_value:
                    return False
            elif operator in ("greater_than", "less_than"):
                number, threshold = _number(raw), _number(value)
                if number is None or threshold is None:
                    return False
                if operator == "greater_than" and not number > threshold:
                    return False
                if operator == "less_than" and not number < threshold:
                    return False
            elif operator == "in":
                if record_value not in _options(value):
                    return False

        return True

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "owner": self.owner,
            "conditions": self.conditions,
            "priority": self.priority,
            "assigned_count": self.assigned_count,
            "errors": self.errors(),
        }


class Territory:
    """A named territory definition."""

    def __init__(self, name: str, owner: str, criteria: dict):
        self.name = name
        self.owner = owner
        self.criteria = criteria or {}  # {field: value or [values]}

    def matches(self, record: dict) -> bool:
        """True when every criteria field holds one of its allowed values. Empty criteria match nothing."""
        if not isinstance(self.criteria, dict) or not self.criteria:
            return False
        for field, values in self.criteria.items():
            if field not in record or not is_filled(record.get(field)):
                return False
            if _key(record.get(field)) not in _options(values):
                return False
        return True

    def to_dict(self) -> dict:
        return {"name": self.name, "owner": self.owner, "criteria": self.criteria}


class RoutingEngine:
    """Routes leads to owners based on rules, territories, or round-robin."""

    def __init__(self):
        self.rules: list[RoutingRule] = []
        self.territories: list[Territory] = []
        self.round_robin_queue: list[str] = []
        self._rr_index: int = 0
        self.routing_log: list[dict] = []
        self.rule_errors: dict[str, list[str]] = {}

    def add_rule(self, name: str, owner: str, conditions: list[dict],
                 priority: int = 0) -> RoutingRule:
        """Add a rule. Adding the very same rule again returns the existing one."""
        for existing in self.rules:
            if (existing.name == name and existing.owner == owner
                    and existing.conditions == (conditions or []) and existing.priority == priority):
                return existing
        rule = RoutingRule(name, owner, conditions, priority)
        self.rules.append(rule)
        self.rules.sort(key=lambda r: r.priority, reverse=True)
        return rule

    def add_territory(self, name: str, owner: str, criteria: dict) -> Territory:
        """Add a territory. A territory with the same name is replaced."""
        territory = Territory(name, owner, criteria)
        for position, existing in enumerate(self.territories):
            if existing.name == name:
                self.territories[position] = territory
                return territory
        self.territories.append(territory)
        return territory

    def set_round_robin(self, owners: list[str]):
        """Configure round-robin distribution among owners."""
        self.round_robin_queue = list(owners or [])
        self._rr_index = 0

    def _next_round_robin(self) -> str:
        if not self.round_robin_queue:
            return "unassigned"
        owner = self.round_robin_queue[self._rr_index % len(self.round_robin_queue)]
        self._rr_index += 1
        return owner

    def route_record(self, record: dict) -> dict:
        """Route a single record. Returns assignment info."""
        # 1. Try rules (highest priority first)
        for rule in self.rules:
            if rule.matches(record):
                rule.assigned_count += 1
                return {
                    "owner": rule.owner,
                    "method": "rule",
                    "rule_name": rule.name,
                }

        # 2. Try territories
        for territory in self.territories:
            if territory.matches(record):
                return {
                    "owner": territory.owner,
                    "method": "territory",
                    "territory_name": territory.name,
                }

        # 3. Fall back to round-robin
        if self.round_robin_queue:
            return {
                "owner": self._next_round_robin(),
                "method": "round_robin",
            }

        return {"owner": "unassigned", "method": "none"}

    def route_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Route all records in a DataFrame."""
        df = df.copy()
        assignments = [self.route_record(record) for record in df.to_dict("records")]

        df["assigned_owner"] = pd.Series([a["owner"] for a in assignments], index=df.index, dtype=object)
        df["routing_method"] = pd.Series([a["method"] for a in assignments], index=df.index, dtype=object)

        # Rules that could not match anything in this data, and why
        self.rule_errors = {}
        for rule in self.rules:
            problems = rule.errors(columns=list(df.columns))
            if problems:
                self.rule_errors[rule.name] = problems
        for territory in self.territories:
            missing = [str(f) for f in (territory.criteria or {}) if f not in df.columns]
            if not territory.criteria:
                self.rule_errors[f"territory:{territory.name}"] = ["The territory has no criteria, so it matches no record."]
            elif missing:
                self.rule_errors[f"territory:{territory.name}"] = [f"Column '{f}' is not in the data." for f in missing]

        # Log
        self.routing_log.append({
            "timestamp": datetime.now().isoformat(),
            "records_routed": len(df),
            "by_method": pd.Series([a["method"] for a in assignments], dtype=object).value_counts().to_dict(),
            "by_owner": pd.Series([a["owner"] for a in assignments], dtype=object).value_counts().to_dict(),
            "rule_errors": dict(self.rule_errors),
        })

        return df

    def get_stats(self) -> dict:
        return {
            "rules_count": len(self.rules),
            "territories_count": len(self.territories),
            "round_robin_owners": len(self.round_robin_queue),
            "total_routed": sum(r.assigned_count for r in self.rules),
            "routing_log_entries": len(self.routing_log),
            "rule_errors": dict(self.rule_errors),
        }

    def get_distribution(self, df: pd.DataFrame) -> dict:
        """Get current routing distribution from a routed DataFrame."""
        if "assigned_owner" not in df.columns:
            return {"error": "DataFrame not routed yet"}

        return {
            "by_owner": df["assigned_owner"].value_counts().to_dict(),
            "by_method": df["routing_method"].value_counts().to_dict() if "routing_method" in df.columns else {},
            "unassigned": int((df["assigned_owner"] == "unassigned").sum()),
            "rule_errors": dict(self.rule_errors),
        }
