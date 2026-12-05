"""Formatting rules engine: reusable "if the value looks like this, change it like that" rules.

A rule that cannot work (unknown condition or action, a bad regex, a replace
without "old->new") never changes a cell. ``apply_rules`` lists such rules
under "skipped" with the reason.
"""

from __future__ import annotations

import re
from datetime import datetime

import pandas as pd

CONDITIONS = (
    "equals", "contains", "starts_with", "ends_with", "matches_regex",
    "is_empty", "not_empty", "length_gt", "length_lt",
)
ACTIONS = (
    "replace", "set_value", "prefix", "suffix", "uppercase", "lowercase",
    "titlecase", "strip", "regex_replace", "remove", "truncate",
)


def _as_text(value) -> str:
    return "" if value is None else str(value)


def _split_arrow(spec: str) -> tuple[str, str] | None:
    """Read "old->new". Returns None unless there is exactly one arrow and something to find.

    Spaces around the arrow are ignored ("foo -> bar"), except when the part
    to find is only spaces (" ->_" replaces each space).
    """
    parts = spec.split("->")
    if len(parts) != 2:
        return None
    find = parts[0].strip() or parts[0]
    if find == "":
        return None
    return find, parts[1].strip()


def _cell_text(value) -> str:
    """A cell as text. Missing gives "", and a whole number read as a float gives "5", not "5.0"."""
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


class FormattingRule:
    """A single formatting rule: if condition, then transform."""

    def __init__(self, rule_id: str, name: str, field: str,
                 condition: str, condition_value: str,
                 action: str, action_value: str = ""):
        self.rule_id = rule_id
        self.name = name
        self.field = field
        self.condition = condition  # one of CONDITIONS
        self.condition_value = _as_text(condition_value)
        self.action = action  # one of ACTIONS
        self.action_value = _as_text(action_value)
        self.created_at = datetime.now().isoformat()
        self.times_applied = 0

    def error(self) -> str | None:
        """Why this rule cannot run, or None when it can."""
        if self.condition not in CONDITIONS:
            return f"Unknown condition: {self.condition!r}"
        if self.action not in ACTIONS:
            return f"Unknown action: {self.action!r}"
        if self.condition == "matches_regex":
            try:
                re.compile(self.condition_value)
            except re.error as exc:
                return f"Condition is not a valid regex: {exc}"
        if self.condition in ("length_gt", "length_lt"):
            try:
                int(self.condition_value)
            except ValueError:
                return f"Condition needs a whole number, got {self.condition_value!r}"
        if self.action in ("replace", "regex_replace"):
            spec = _split_arrow(self.action_value)
            if spec is None:
                return f"Action {self.action} needs 'old->new', got {self.action_value!r}"
            if self.action == "regex_replace":
                try:
                    re.compile(spec[0]).sub(spec[1], "")
                except (re.error, IndexError) as exc:
                    return f"Action is not a valid regex replacement: {exc}"
        return None

    def matches(self, value: str) -> bool:
        """Check if value matches the condition. A condition that cannot be read matches nothing."""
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
            try:
                return bool(re.search(self.condition_value, value, re.IGNORECASE))
            except re.error:
                return False
        elif self.condition == "is_empty":
            return not value.strip()
        elif self.condition == "not_empty":
            return bool(value.strip())
        elif self.condition in ("length_gt", "length_lt"):
            try:
                limit = int(self.condition_value)
            except ValueError:
                return False
            return len(value) > limit if self.condition == "length_gt" else len(value) < limit
        return False

    def apply(self, value: str) -> str:
        """Apply the action to transform the value. An action that cannot be read changes nothing."""
        if value is None:
            value = ""
        value = str(value)

        if self.action == "replace":
            spec = _split_arrow(self.action_value)
            if spec is None:
                return value
            return value.replace(spec[0], spec[1])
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
            spec = _split_arrow(self.action_value)
            if spec is None:
                return value
            try:
                return re.sub(spec[0], spec[1], value)
            except (re.error, IndexError):
                return value
        elif self.action == "remove":
            return value.replace(self.action_value, "") if self.action_value else value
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
        """Add a formatting rule.

        A rule that cannot run is still stored, but the result carries an
        "error" and the rule is skipped when rules are applied.
        """
        rule = FormattingRule(rule_id, name, field, condition, condition_value, action, action_value)
        self.rules[rule_id] = rule
        result = rule.to_dict()
        problem = rule.error()
        if problem:
            result["error"] = problem
        return result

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
        """Apply formatting rules to a DataFrame.

        With ``rule_set`` only that set runs, and an unknown set name runs
        nothing and reports an "error". With ``rule_ids`` only those rules run
        (an empty list runs nothing). With neither, every rule runs.
        """
        df = df.copy()
        error = None

        if rule_set is not None:
            if rule_set in self.rule_sets:
                ids_to_apply = list(self.rule_sets[rule_set])
            else:
                ids_to_apply = []
                error = f"Unknown rule set: {rule_set!r}"
        elif rule_ids is not None:
            ids_to_apply = list(rule_ids)
        else:
            ids_to_apply = list(self.rules.keys())

        total_changes = 0
        rules_applied = 0
        skipped = []

        for rule_id in ids_to_apply:
            rule = self.rules.get(rule_id)
            if not rule:
                skipped.append({"rule_id": rule_id, "reason": "Rule not found"})
                continue
            problem = rule.error()
            if problem:
                skipped.append({"rule_id": rule_id, "reason": problem})
                continue
            if rule.field not in df.columns:
                skipped.append({"rule_id": rule_id, "reason": f"Column '{rule.field}' not found"})
                continue

            old_values = df[rule.field].tolist()
            new_values = list(old_values)
            changes = 0
            for position, val in enumerate(old_values):
                val_str = _cell_text(val)
                if rule.matches(val_str):
                    new_val = rule.apply(val_str)
                    if new_val != val_str:
                        new_values[position] = new_val
                        changes += 1

            if changes > 0:
                # Built as an object column first, so text can go into a number column.
                df[rule.field] = pd.Series(new_values, index=df.index, dtype=object).infer_objects()
                rule.times_applied += changes
                rules_applied += 1
                total_changes += changes

        report = {
            "rules_evaluated": len(ids_to_apply),
            "rules_applied": rules_applied,
            "total_changes": total_changes,
        }
        if skipped:
            report["skipped"] = skipped
        if error:
            report["error"] = error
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
