"""Sync conflict resolution — handle conflicts when syncing between systems."""

from __future__ import annotations

from datetime import datetime
from collections import defaultdict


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
        - manual: Flag for manual review
        """
        valid_strategies = [
            "most_recent", "source_wins", "crm_wins", "most_complete",
            "highest_value", "lowest_value", "most_advanced", "manual",
        ]
        if strategy not in valid_strategies:
            return {"error": f"Invalid strategy. Options: {valid_strategies}"}

        self.rules[field] = strategy
        return {"field": field, "strategy": strategy, "status": "set"}

    def set_default_strategy(self, strategy: str) -> dict:
        self.default_strategy = strategy
        return {"default_strategy": strategy}

    def get_rules(self) -> dict:
        return {
            "field_rules": self.rules,
            "default_strategy": self.default_strategy,
            "built_in_rules": self.field_rules,
        }

    def resolve_conflict(self, field: str, source_value, crm_value,
                         source_timestamp: str = None,
                         crm_timestamp: str = None) -> dict:
        """Resolve a single field conflict."""
        # Determine strategy
        strategy = self.rules.get(field)
        if not strategy:
            # Check built-in rules by field type
            for key, rule in self.field_rules.items():
                if key in field.lower():
                    strategy = rule
                    break
        if not strategy:
            strategy = self.default_strategy

        # Resolve
        winner, reason = self._apply_strategy(
            strategy, field, source_value, crm_value,
            source_timestamp, crm_timestamp
        )

        conflict_entry = {
            "field": field,
            "source_value": str(source_value),
            "crm_value": str(crm_value),
            "winner": winner,
            "winning_value": source_value if winner == "source" else crm_value,
            "strategy": strategy,
            "reason": reason,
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

        all_fields = set(list(source_record.keys()) + list(crm_record.keys()))

        for field in all_fields:
            source_val = source_record.get(field)
            crm_val = crm_record.get(field)

            # No conflict if values match or one is missing
            if source_val == crm_val:
                resolved[field] = source_val
                continue
            if source_val is None or source_val == "":
                resolved[field] = crm_val
                continue
            if crm_val is None or crm_val == "":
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
        }

    def get_conflict_log(self, limit: int = 50) -> list[dict]:
        return self.conflict_log[-limit:]

    def get_stats(self) -> dict:
        return {
            "total_conflicts_resolved": len(self.conflict_log),
            "by_strategy": dict(self.stats),
            "rules_configured": len(self.rules),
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
            if source_ts and crm_ts:
                try:
                    s_dt = datetime.fromisoformat(source_ts)
                    c_dt = datetime.fromisoformat(crm_ts)
                    if s_dt >= c_dt:
                        return "source", f"Source is more recent ({source_ts})"
                    return "crm", f"CRM is more recent ({crm_ts})"
                except (ValueError, TypeError):
                    pass
            return "source", "Default to source (no timestamps)"

        elif strategy == "most_complete":
            s_len = len(str(source_value)) if source_value else 0
            c_len = len(str(crm_value)) if crm_value else 0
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
            stages = ["lead", "mql", "sql", "opportunity", "customer"]
            s_idx = _stage_index(str(source_value).lower(), stages)
            c_idx = _stage_index(str(crm_value).lower(), stages)
            if s_idx >= c_idx:
                return "source", "Source is more advanced stage"
            return "crm", "CRM is more advanced stage"

        elif strategy == "manual":
            return "source", "Flagged for manual review"

        return "source", "Default resolution"


def _stage_index(value: str, stages: list[str]) -> int:
    """Find stage position in progression."""
    for i, stage in enumerate(stages):
        if stage in value:
            return i
    return -1
