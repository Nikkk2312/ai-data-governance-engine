"""Golden record creation — build the single best canonical record from multiple sources."""

from __future__ import annotations

from datetime import datetime

import pandas as pd


class SurvivorshipRule:
    """Rule for selecting the winning value when merging records."""

    def __init__(self, field: str, strategy: str = "most_complete", priority_sources: list[str] = None):
        self.field = field
        self.strategy = strategy  # most_complete, most_recent, longest, source_priority, most_common
        self.priority_sources = priority_sources or []

    def to_dict(self) -> dict:
        return {"field": self.field, "strategy": self.strategy, "priority_sources": self.priority_sources}


class GoldenRecordBuilder:
    """Builds golden (canonical) records from duplicate clusters."""

    def __init__(self):
        self.default_strategy = "most_complete"
        self.field_rules: dict[str, SurvivorshipRule] = {}
        self.merge_log: list[dict] = []
        self._load_defaults()

    def _load_defaults(self):
        """Load default survivorship rules."""
        self.field_rules["email"] = SurvivorshipRule("email", "most_complete")
        self.field_rules["phone"] = SurvivorshipRule("phone", "most_complete")
        self.field_rules["title"] = SurvivorshipRule("title", "longest")
        self.field_rules["company"] = SurvivorshipRule("company", "longest")
        self.field_rules["name"] = SurvivorshipRule("name", "longest")
        self.field_rules["country"] = SurvivorshipRule("country", "most_complete")
        self.field_rules["score"] = SurvivorshipRule("score", "highest")

    def set_rule(self, field: str, strategy: str, priority_sources: list[str] = None):
        """Set survivorship rule for a field."""
        self.field_rules[field] = SurvivorshipRule(field, strategy, priority_sources)

    def build_golden_record(self, records: list[dict]) -> dict:
        """Build a single golden record from a list of duplicate records."""
        if not records:
            return {}
        if len(records) == 1:
            return records[0].copy()

        golden = {}
        all_fields = set()
        for r in records:
            all_fields.update(r.keys())

        for field in all_fields:
            values = [r.get(field) for r in records if r.get(field) is not None
                     and str(r.get(field)).strip() != "" and str(r.get(field)) != "nan"]

            if not values:
                golden[field] = None
                continue

            # Find matching rule
            rule = self._find_rule(field)
            golden[field] = self._apply_strategy(values, rule.strategy)

        golden["_golden_record"] = True
        golden["_source_count"] = len(records)
        golden["_merged_at"] = datetime.now().isoformat()

        return golden

    def merge_duplicates(self, df: pd.DataFrame, duplicate_pairs: list[tuple[int, int]]) -> tuple[pd.DataFrame, dict]:
        """Merge duplicate pairs into golden records."""
        df = df.copy()

        # Group pairs into clusters
        clusters = self._cluster_pairs(duplicate_pairs, len(df))
        merged_count = 0
        indices_to_drop = set()

        for cluster in clusters:
            if len(cluster) < 2:
                continue

            # Build golden record from cluster
            records = [df.loc[idx].to_dict() for idx in cluster if idx in df.index]
            golden = self.build_golden_record(records)

            # Keep the first record as the survivor, update it
            survivor_idx = cluster[0]
            for field, value in golden.items():
                if field.startswith("_"):
                    continue
                if field in df.columns:
                    df.at[survivor_idx, field] = value

            # Mark others for removal
            for idx in cluster[1:]:
                indices_to_drop.add(idx)

            merged_count += 1
            self.merge_log.append({
                "cluster_size": len(cluster),
                "survivor_idx": survivor_idx,
                "removed_indices": list(cluster[1:]),
                "timestamp": datetime.now().isoformat(),
            })

        # Drop merged records
        df = df.drop(index=[i for i in indices_to_drop if i in df.index])

        report = {
            "clusters_merged": merged_count,
            "records_removed": len(indices_to_drop),
            "records_remaining": len(df),
            "strategy_used": self.default_strategy,
        }

        return df, report

    def preview_merge(self, records: list[dict]) -> dict:
        """Preview what a golden record would look like without actually merging."""
        golden = self.build_golden_record(records)
        field_sources = {}

        for field in golden:
            if field.startswith("_"):
                continue
            values_with_source = []
            for i, r in enumerate(records):
                val = r.get(field)
                if val is not None and str(val).strip() and str(val) != "nan":
                    values_with_source.append({"source": i, "value": str(val)})
            field_sources[field] = {
                "winning_value": str(golden.get(field, "")),
                "candidates": values_with_source,
                "strategy": self._find_rule(field).strategy,
            }

        return {
            "golden_record": {k: v for k, v in golden.items() if not str(k).startswith("_")},
            "field_sources": field_sources,
            "source_records": len(records),
        }

    def _apply_strategy(self, values: list, strategy: str):
        """Apply survivorship strategy to select winning value."""
        if not values:
            return None

        str_values = [str(v) for v in values]

        if strategy == "most_complete":
            # Longest non-empty value
            return max(values, key=lambda v: len(str(v).strip()))

        elif strategy == "most_recent":
            # Last value (assuming order = recency)
            return values[-1]

        elif strategy == "longest":
            return max(values, key=lambda v: len(str(v).strip()))

        elif strategy == "shortest":
            return min(values, key=lambda v: len(str(v).strip()))

        elif strategy == "highest":
            try:
                return max(float(v) for v in values if v is not None)
            except (ValueError, TypeError):
                return values[0]

        elif strategy == "lowest":
            try:
                return min(float(v) for v in values if v is not None)
            except (ValueError, TypeError):
                return values[0]

        elif strategy == "most_common":
            from collections import Counter
            counts = Counter(str_values)
            return counts.most_common(1)[0][0]

        elif strategy == "first":
            return values[0]

        elif strategy == "last":
            return values[-1]

        return values[0]

    def _find_rule(self, field: str) -> SurvivorshipRule:
        """Find the best matching rule for a field."""
        if field in self.field_rules:
            return self.field_rules[field]
        # Partial match
        for key, rule in self.field_rules.items():
            if key in field.lower():
                return rule
        return SurvivorshipRule(field, self.default_strategy)

    def _cluster_pairs(self, pairs: list[tuple[int, int]], n: int) -> list[list[int]]:
        """Convert pairs into clusters using union-find."""
        parent = list(range(n))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb

        for a, b in pairs:
            if a < n and b < n:
                union(a, b)

        clusters_map = {}
        for i in range(n):
            root = find(i)
            if root not in clusters_map:
                clusters_map[root] = []
            clusters_map[root].append(i)

        return [c for c in clusters_map.values() if len(c) > 1]

    def get_stats(self) -> dict:
        return {
            "total_merges": len(self.merge_log),
            "rules_configured": len(self.field_rules),
            "default_strategy": self.default_strategy,
            "rules": {k: v.to_dict() for k, v in self.field_rules.items()},
        }
