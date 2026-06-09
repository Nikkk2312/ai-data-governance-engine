"""Formatting rules engine — define reusable if/then formatting rules."""

from __future__ import annotations

import re
from datetime import datetime

import pandas as pd


class FormattingRule:
    """A single formatting rule: if condition, then transform."""

    def __init__(self, rule_id: str, name: str, field: str,
                 condition: str, condition_value: str,
                 action: str, action_value: str = ""):
        self.rule_id = rule_id
        self.name = name
        self.field = field
        self.condition = condition  # equals, contains, starts_with, ends_with, matches_regex, is_empty, not_empty
        self.condition_value = condition_value
        self.action = action  # replace, prefix, suffix, uppercase, lowercase, titlecase, strip, regex_replace, set_value
        self.action_value = action_value
        self.created_at = datetime.now().isoformat()
        self.times_applied = 0

    def matches(self, value: str) -> bool:
        """Check if value matches the condition."""
        if value is None:
            value = ""
        value = str(value)

        if self.condition == "equals":
            return value.lower() == self.condition_value.lower()
        elif self.condition == "contains":
            return self.condition_value.lower() in value.lower()
        elif self.condition == "starts_with":
            return value.lower().startswith(self.condition_value.lower())
        elif self.condition == "ends_with":
            return value.lower().endswith(self.condition_value.lower())
        elif self.condition == "matches_regex":
            return bool(re.search(self.condition_value, value, re.IGNORECASE))
        elif self.condition == "is_empty":
            return not value.strip()
        elif self.condition == "not_empty":
            return bool(value.strip())
        elif self.condition == "length_gt":
            return len(value) > int(self.condition_value)
        elif self.condition == "length_lt":
            return len(value) < int(self.condition_value)
        return False

    def apply(self, value: str) -> str:
        """Apply the action to transform the value."""
        if value is None:
            value = ""
        value = str(value)

        if self.action == "replace":
            parts = self.action_value.split("->")
            if len(parts) == 2:
                return value.replace(parts[0].strip(), parts[1].strip())
            return self.action_value
        elif self.action == "set_value":
            return self.action_value
        elif self.action == "prefix":
            return self.action_value + value
        elif self.action == "suffix":
            return value + self.action_value
        elif self.action == "uppercase":
            return value.upper()
        elif self.action == "lowercase":
            return value.lower()
        elif self.action == "titlecase":
            return value.title()
        elif self.action == "strip":
            return value.strip()
        elif self.action == "regex_replace":
            parts = self.action_value.split("->")
            if len(parts) == 2:
                return re.sub(parts[0].strip(), parts[1].strip(), value)
            return value
        elif self.action == "remove":
            return value.replace(self.action_value, "")
        elif self.action == "truncate":
            max_len = int(self.action_value) if self.action_value.isdigit() else 100
            return value[:max_len]
        return value

    def to_dict(self) -> dict:
        return {
            "rule_id": self.rule_id,
            "name": self.name,
            "field": self.field,
            "condition": self.condition,
            "condition_value": self.condition_value,
            "action": self.action,
            "action_value": self.action_value,
            "times_applied": self.times_applied,
            "created_at": self.created_at,
        }


class FormattingRulesEngine:
    """Manages and applies formatting rules."""

    def __init__(self):
        self.rules: dict[str, FormattingRule] = {}
        self.rule_sets: dict[str, list[str]] = {}  # set_name -> [rule_ids]
        self.execution_log: list[dict] = []

    def add_rule(self, rule_id: str, name: str, field: str,
                 condition: str, condition_value: str,
                 action: str, action_value: str = "") -> dict:
        """Add a formatting rule."""
        rule = FormattingRule(rule_id, name, field, condition, condition_value, action, action_value)
        self.rules[rule_id] = rule
        return rule.to_dict()

    def remove_rule(self, rule_id: str) -> dict:
        if rule_id in self.rules:
            del self.rules[rule_id]
            return {"removed": True}
        return {"error": "Rule not found"}

    def create_rule_set(self, set_name: str, rule_ids: list[str]) -> dict:
        """Group rules into a reusable set."""
        self.rule_sets[set_name] = rule_ids
        return {"set_name": set_name, "rules": len(rule_ids)}

    def apply_rules(self, df: pd.DataFrame, rule_ids: list[str] = None,
                    rule_set: str = None) -> tuple[pd.DataFrame, dict]:
        """Apply formatting rules to a DataFrame."""
        df = df.copy()

        if rule_set and rule_set in self.rule_sets:
            ids_to_apply = self.rule_sets[rule_set]
        elif rule_ids:
            ids_to_apply = rule_ids
        else:
            ids_to_apply = list(self.rules.keys())

        total_changes = 0
        rules_applied = 0

        for rule_id in ids_to_apply:
            rule = self.rules.get(rule_id)
            if not rule:
                continue
            if rule.field not in df.columns:
                continue

            changes = 0
            for idx in df.index:
                val = df.at[idx, rule.field]
                val_str = str(val) if pd.notna(val) else ""
                if rule.matches(val_str):
                    new_val = rule.apply(val_str)
                    if new_val != val_str:
                        df.at[idx, rule.field] = new_val
                        changes += 1

            if changes > 0:
                rule.times_applied += changes
                rules_applied += 1
                total_changes += changes

        report = {
            "rules_evaluated": len(ids_to_apply),
            "rules_applied": rules_applied,
            "total_changes": total_changes,
        }
        self.execution_log.append({**report, "timestamp": datetime.now().isoformat()})
        return df, report

    def list_rules(self) -> list[dict]:
        return [r.to_dict() for r in self.rules.values()]

    def list_rule_sets(self) -> dict:
        return self.rule_sets

    def get_stats(self) -> dict:
        return {
            "total_rules": len(self.rules),
            "rule_sets": len(self.rule_sets),
            "total_executions": len(self.execution_log),
            "total_changes_made": sum(e["total_changes"] for e in self.execution_log),
        }
