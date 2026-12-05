"""Sync conflict resolution: handle conflicts when syncing between systems."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from collections import defaultdict

from engine.columns import is_filled, text


VALID_STRATEGIES = [
    "most_recent", "source_wins", "crm_wins", "most_complete",
    "highest_value", "lowest_value", "most_advanced", "manual",
]

# Lifecycle stages in order. Long and short labels both rank ("marketing_qualified" and "mql").
STAGE_ORDER = ["subscriber", "lead", "mql", "sql", "opportunity", "customer", "evangelist"]
_STAGE_ALIASES = {
    "marketing_qualified": "mql", "marketing_qualified_lead": "mql", "mql": "mql",
    "sales_qualified": "sql", "sales_qualified_lead": "sql", "sql": "sql",
    "sales_accepted": "sql", "sales_accepted_lead": "sql", "sal": "sql",
    "subscriber": "subscriber", "lead": "lead", "prospect": "lead",
    "opportunity": "opportunity", "opp": "opportunity",
    "customer": "customer", "closed_won": "customer", "won": "customer",
    "evangelist": "evangelist", "advocate": "evangelist", "champion": "evangelist",
}
# Phrases looked for inside a longer label, most specific first
_STAGE_PHRASES = [
    ("marketing_qualified", "mql"), ("sales_qualified", "sql"), ("sales_accepted", "sql"),
    ("evangelist", "evangelist"), ("customer", "customer"), ("opportunity", "opportunity"),
    ("subscriber", "subscriber"), ("lead", "lead"),
]

# When a field name holds several rule words, the one listed first here decides
_RULE_PRIORITY = ["company", "stage", "status", "score", "email", "phone", "title", "address", "name"]


def _stage_key(value) -> str | None:
    """One spelling for a stage label, or None when it is not a known stage."""
    label = re.sub(r"[^a-z0-9]+", "_", text(value).lower()).strip("_")
    if not label:
        return None
    if label in _STAGE_ALIASES:
        return _STAGE_ALIASES[label]
    words = label.split("_")
    for phrase, key in _STAGE_PHRASES:
        phrase_words = phrase.split("_")
        for start in range(len(words) - len(phrase_words) + 1):
            if words[start:start + len(phrase_words)] == phrase_words:
                return key
    return None


def _parse_time(value) -> datetime | None:
    """A timestamp as UTC without tzinfo, so stamps with and without a timezone can be compared."""
    if not is_filled(value):
        return None
    try:
        stamp = datetime.fromisoformat(text(value).replace("Z", "+00:00"))
    except (ValueError, TypeError):
        return None
    if stamp.tzinfo is not None:
        stamp = stamp.astimezone(timezone.utc).replace(tzinfo=None)
    return stamp


class SyncConflictResolver:
    """Resolves conflicts when two systems have different values for the same field."""

    def __init__(self):
        self.rules: dict[str, str] = {}  # field -> resolution_strategy
        self.default_strategy = "most_recent"
        self.conflict_log: list[dict] = []
        self.stats = defaultdict(int)

        # Default rules by field type
        self.field_rules = {
            "email": "source_wins",
            "phone": "most_complete",
            "name": "most_complete",
            "title": "most_recent",
            "company": "most_recent",
            "address": "most_complete",
            "score": "highest_value",
            "stage": "most_advanced",
            "status": "most_recent",
        }

    def set_rule(self, field: str, strategy: str) -> dict:
        """Set conflict resolution strategy for a field.

        Strategies:
        - most_recent: Use the most recently updated value
        - source_wins: Enrichment/external source always wins
        - crm_wins: CRM value always wins
        - most_complete: Use the longer/more complete value
        - highest_value: Use the numerically highest value
        - lowest_value: Use the numerically lowest value
        - most_advanced: For stages, use the more advanced stage
        - manual: Keep the CRM value and flag the field for a person to decide
        """
        if strategy not in VALID_STRATEGIES:
            return {"error": f"Invalid strategy. Options: {VALID_STRATEGIES}"}

        self.rules[field] = strategy
        return {"field": field, "strategy": strategy, "status": "set"}

    def set_default_strategy(self, strategy: str) -> dict:
        if strategy not in VALID_STRATEGIES:
            return {"error": f"Invalid strategy. Options: {VALID_STRATEGIES}",
                    "default_strategy": self.default_strategy}
        self.default_strategy = strategy
        return {"default_strategy": strategy}

    def get_rules(self) -> dict:
        return {
            "field_rules": self.rules,
            "default_strategy": self.default_strategy,
            "built_in_rules": self.field_rules,
        }

    def _built_in_rule(self, field: str) -> str | None:
        """The built-in rule for a field name, matched on whole words of the name.

        "company_name" follows the company rule, not the person-name rule, and
        "username" follows no built-in rule at all.
        """
        lower = str(field).lower()
        if lower in self.field_rules:
            return self.field_rules[lower]
        words = set(re.split(r"[^a-z0-9]+", lower)) - {""}
        matches = [key for key in self.field_rules if key in words]
        if not matches:
            return None
        matches.sort(key=lambda key: _RULE_PRIORITY.index(key) if key in _RULE_PRIORITY else len(_RULE_PRIORITY))
        return self.field_rules[matches[0]]

    def resolve_conflict(self, field: str, source_value, crm_value,
                         source_timestamp: str = None,
                         crm_timestamp: str = None) -> dict:
        """Resolve a single field conflict."""
        # Determine strategy: a rule set for this field, then a built-in rule, then the default
        strategy = self.rules.get(field) or self._built_in_rule(field) or self.default_strategy

        # Resolve
        winner, reason = self._apply_strategy(
            strategy, field, source_value, crm_value,
            source_timestamp, crm_timestamp
        )

        needs_review = winner == "manual_review"
        conflict_entry = {
            "field": field,
            "source_value": str(source_value),
            "crm_value": str(crm_value),
            "winner": winner,
            # Until a person decides, the value already in the CRM stays
            "winning_value": source_value if winner == "source" else crm_value,
            "strategy": strategy,
            "reason": reason,
            "needs_review": needs_review,
            "timestamp": datetime.now().isoformat(),
        }
        self.conflict_log.append(conflict_entry)
        self.stats[strategy] += 1

        return conflict_entry

    def resolve_record(self, source_record: dict, crm_record: dict,
                       source_timestamp: str = None,
                       crm_timestamp: str = None) -> dict:
        """Resolve all conflicts for a full record."""
        resolved = {}
        conflicts = []

        # Keep the field order of the records (CRM first), so the result is stable
        all_fields = list(dict.fromkeys(list(crm_record.keys()) + list(source_record.keys())))

        for field in all_fields:
            source_val = source_record.get(field)
            crm_val = crm_record.get(field)
            source_filled = is_filled(source_val)
            crm_filled = is_filled(crm_val)

            # No conflict if one side is missing (None, NaN, blank) or the values match
            if not source_filled and not crm_filled:
                # Two empty values: keep the shared one ("" stays ""), and NaN becomes None
                resolved[field] = source_val if isinstance(source_val, str) and source_val == crm_val else None
                continue
            if not source_filled:
                resolved[field] = crm_val
                continue
            if not crm_filled:
                resolved[field] = source_val
                continue
            if source_val == crm_val:
                resolved[field] = source_val
                continue

            # Conflict exists
            result = self.resolve_conflict(
                field, source_val, crm_val,
                source_timestamp, crm_timestamp
            )
            resolved[field] = result["winning_value"]
            conflicts.append(result)

        return {
            "resolved_record": resolved,
            "conflicts_found": len(conflicts),
            "conflicts": conflicts,
            "needs_review": [c["field"] for c in conflicts if c.get("needs_review")],
        }

    def get_conflict_log(self, limit: int = 50) -> list[dict]:
        return self.conflict_log[-limit:]

    def get_stats(self) -> dict:
        return {
            "total_conflicts_resolved": len(self.conflict_log),
            "by_strategy": dict(self.stats),
            "rules_configured": len(self.rules),
            "flagged_for_review": sum(1 for c in self.conflict_log if c.get("needs_review")),
        }

    def _apply_strategy(self, strategy: str, field: str,
                        source_value, crm_value,
                        source_ts: str, crm_ts: str) -> tuple[str, str]:
        """Apply resolution strategy and return (winner, reason)."""
        if strategy == "source_wins":
            return "source", "Source always wins for this field"

        elif strategy == "crm_wins":
            return "crm", "CRM always wins for this field"

        elif strategy == "most_recent":
            s_dt = _parse_time(source_ts)
            c_dt = _parse_time(crm_ts)
            if s_dt is not None and c_dt is not None:
                if s_dt >= c_dt:
                    return "source", f"Source is more recent ({source_ts})"
                return "crm", f"CRM is more recent ({crm_ts})"
            return "source", "Default to source (no usable timestamps)"

        elif strategy == "most_complete":
            s_len = len(text(source_value))
            c_len = len(text(crm_value))
            if s_len >= c_len:
                return "source", f"Source more complete ({s_len} vs {c_len} chars)"
            return "crm", f"CRM more complete ({c_len} vs {s_len} chars)"

        elif strategy == "highest_value":
            try:
                s_num = float(source_value)
                c_num = float(crm_value)
                if s_num >= c_num:
                    return "source", f"Source has higher value ({s_num})"
                return "crm", f"CRM has higher value ({c_num})"
            except (ValueError, TypeError):
                return "source", "Could not compare numerically"

        elif strategy == "lowest_value":
            try:
                s_num = float(source_value)
                c_num = float(crm_value)
                if s_num <= c_num:
                    return "source", f"Source has lower value ({s_num})"
                return "crm", f"CRM has lower value ({c_num})"
            except (ValueError, TypeError):
                return "source", "Could not compare numerically"

        elif strategy == "most_advanced":
            s_idx = _stage_index(source_value, STAGE_ORDER)
            c_idx = _stage_index(crm_value, STAGE_ORDER)
            if s_idx < 0 and c_idx >= 0:
                return "crm", "Source stage is not a known stage, CRM stage kept"
            if s_idx >= c_idx:
                return "source", "Source is more advanced stage"
            return "crm", "CRM is more advanced stage"

        elif strategy == "manual":
            return "manual_review", "Flagged for manual review. The CRM value is kept until a person decides"

        return "source", "Default resolution"


def _stage_index(value, stages: list[str]) -> int:
    """Position of a stage label in the progression. Unknown labels give -1.

    Long and short labels rank the same: "marketing_qualified", "Marketing
    Qualified Lead" and "mql" all sit at the position of "mql".
    """
    key = _stage_key(value)
    if key is not None and key in stages:
        return stages.index(key)
    # A custom progression: fall back to an exact match on the cleaned label
    label = text(value).lower()
    return stages.index(label) if label in stages else -1
