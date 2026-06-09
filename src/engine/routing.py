"""Lead routing engine — territory-based, round-robin, score-based assignment."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd


class RoutingRule:
    """A single routing rule that assigns leads to an owner."""

    def __init__(self, name: str, owner: str, conditions: list[dict] = None,
                 priority: int = 0):
        self.name = name
        self.owner = owner  # rep name or ID
        self.conditions = conditions or []  # [{field, operator, value}]
        self.priority = priority
        self.assigned_count = 0

    def matches(self, record: dict) -> bool:
        """Check if a record matches this rule's conditions."""
        for cond in self.conditions:
            field = cond.get("field", "")
            operator = cond.get("operator", "equals")
            value = cond.get("value", "")

            record_value = str(record.get(field, "")).strip()

            if operator == "equals":
                if record_value.lower() != str(value).lower():
                    return False
            elif operator == "contains":
                if str(value).lower() not in record_value.lower():
                    return False
            elif operator == "greater_than":
                try:
                    if float(record_value) <= float(value):
                        return False
                except (ValueError, TypeError):
                    return False
            elif operator == "less_than":
                try:
                    if float(record_value) >= float(value):
                        return False
                except (ValueError, TypeError):
                    return False
            elif operator == "in":
                values = [v.strip().lower() for v in str(value).split(",")]
                if record_value.lower() not in values:
                    return False

        return True

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "owner": self.owner,
            "conditions": self.conditions,
            "priority": self.priority,
            "assigned_count": self.assigned_count,
        }


class Territory:
    """A named territory definition."""

    def __init__(self, name: str, owner: str, criteria: dict):
        self.name = name
        self.owner = owner
        self.criteria = criteria  # {field: [values]}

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

    def add_rule(self, name: str, owner: str, conditions: list[dict],
                 priority: int = 0) -> RoutingRule:
        rule = RoutingRule(name, owner, conditions, priority)
        self.rules.append(rule)
        self.rules.sort(key=lambda r: r.priority, reverse=True)
        return rule

    def add_territory(self, name: str, owner: str, criteria: dict) -> Territory:
        territory = Territory(name, owner, criteria)
        self.territories.append(territory)
        return territory

    def set_round_robin(self, owners: list[str]):
        """Configure round-robin distribution among owners."""
        self.round_robin_queue = owners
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
            match = True
            for field, values in territory.criteria.items():
                record_val = str(record.get(field, "")).lower()
                if record_val not in [v.lower() for v in values]:
                    match = False
                    break
            if match:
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
        assignments = []

        for _, row in df.iterrows():
            record = row.to_dict()
            result = self.route_record(record)
            assignments.append(result)

        df["assigned_owner"] = [a["owner"] for a in assignments]
        df["routing_method"] = [a["method"] for a in assignments]

        # Log
        self.routing_log.append({
            "timestamp": datetime.now().isoformat(),
            "records_routed": len(df),
            "by_method": pd.Series([a["method"] for a in assignments]).value_counts().to_dict(),
            "by_owner": pd.Series([a["owner"] for a in assignments]).value_counts().to_dict(),
        })

        return df

    def get_stats(self) -> dict:
        return {
            "rules_count": len(self.rules),
            "territories_count": len(self.territories),
            "round_robin_owners": len(self.round_robin_queue),
            "total_routed": sum(r.assigned_count for r in self.rules),
            "routing_log_entries": len(self.routing_log),
        }

    def get_distribution(self, df: pd.DataFrame) -> dict:
        """Get current routing distribution from a routed DataFrame."""
        if "assigned_owner" not in df.columns:
            return {"error": "DataFrame not routed yet"}

        return {
            "by_owner": df["assigned_owner"].value_counts().to_dict(),
            "by_method": df["routing_method"].value_counts().to_dict() if "routing_method" in df.columns else {},
            "unassigned": int((df["assigned_owner"] == "unassigned").sum()),
        }
