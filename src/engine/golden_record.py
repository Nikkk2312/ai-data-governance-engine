"""Golden record creation: build the single best canonical record from multiple sources."""

from __future__ import annotations

from collections import Counter
from datetime import datetime

import pandas as pd

from engine.columns import is_filled


def _is_number(value) -> bool:
    if isinstance(value, bool):
        return False
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return number == number


def _label(value):
    """An index label in a form that is safe to log (numpy numbers become plain numbers)."""
    return value.item() if hasattr(value, "item") else value


class SurvivorshipRule:
    """Rule for selecting the winning value when merging records."""

    def __init__(self, field: str, strategy: str = "most_complete", priority_sources: list[str] = None):
        self.field = field
        self.strategy = strategy  # most_complete, most_recent, longest, shortest, highest, lowest, most_common, first, last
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
        all_fields = []
        for r in records:
            all_fields.extend(f for f in r.keys() if f not in all_fields)

        for field in all_fields:
            # Empty cells (None, NaN, blank text) are never candidates
            values = [r.get(field) for r in records if is_filled(r.get(field))]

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
        """Merge duplicate pairs into golden records.

        Each pair names two rows by their index label (the same labels
        ``df.loc`` uses). A pair that names a label the frame does not have is
        ignored and counted under ``pairs_ignored``: no row is ever invented.
        When the index has repeated labels the pairs are read as row positions.
        """
        df = df.copy()
        n = len(df)

        if df.index.is_unique:
            position_of = {label: pos for pos, label in enumerate(df.index)}
        else:
            position_of = {pos: pos for pos in range(n)}

        valid_pairs = []
        ignored = 0
        for pair in duplicate_pairs or []:
            try:
                a, b = pair[0], pair[1]
                usable = a in position_of and b in position_of and position_of[a] != position_of[b]
            except (TypeError, IndexError, KeyError):
                usable = False
            if usable:
                valid_pairs.append((position_of[a], position_of[b]))
            else:
                ignored += 1

        clusters = self._cluster_pairs(valid_pairs, n)
        merged_count = 0
        positions_to_drop: set[int] = set()

        for cluster in clusters:
            if len(cluster) < 2:
                continue

            # Build golden record from cluster
            records = [df.iloc[pos].to_dict() for pos in cluster]
            golden = self.build_golden_record(records)

            # Keep the first record as the survivor, update it
            survivor = cluster[0]
            for field, value in golden.items():
                if str(field).startswith("_") or field not in df.columns:
                    continue
                current = df.iat[survivor, df.columns.get_loc(field)]
                if not is_filled(value) or (is_filled(current) and current == value):
                    continue
                self._write(df, survivor, field, value)

            # Mark others for removal
            positions_to_drop.update(cluster[1:])

            merged_count += 1
            self.merge_log.append({
                "cluster_size": len(cluster),
                "survivor_idx": _label(df.index[survivor]),
                "removed_indices": [_label(df.index[pos]) for pos in cluster[1:]],
                "timestamp": datetime.now().isoformat(),
            })

        # Drop merged records
        if positions_to_drop:
            df = df.iloc[[pos for pos in range(n) if pos not in positions_to_drop]]

        report = {
            "clusters_merged": merged_count,
            "records_removed": len(positions_to_drop),
            "records_remaining": len(df),
            "strategy_used": self.default_strategy,
            "pairs_ignored": ignored,
        }

        return df, report

    @staticmethod
    def _write(df: pd.DataFrame, position: int, field, value) -> None:
        """Write one cell by position, widening the column when the value does not fit its dtype."""
        dtype = df[field].dtype
        types = pd.api.types
        fits = (
            types.is_object_dtype(dtype)
            or (isinstance(value, str) and types.is_string_dtype(dtype))
            or (isinstance(value, bool) and types.is_bool_dtype(dtype))
            or (_is_number(value) and types.is_float_dtype(dtype))
            or (isinstance(value, int) and not isinstance(value, bool) and types.is_integer_dtype(dtype))
        )
        if not fits:
            try:
                df.iat[position, df.columns.get_loc(field)] = value
                return
            except (TypeError, ValueError):
                df[field] = df[field].astype(object)
        df.iat[position, df.columns.get_loc(field)] = value

    def preview_merge(self, records: list[dict]) -> dict:
        """Preview what a golden record would look like without actually merging."""
        golden = self.build_golden_record(records)
        field_sources = {}

        for field in golden:
            if str(field).startswith("_"):
                continue
            values_with_source = []
            for i, r in enumerate(records):
                val = r.get(field)
                if is_filled(val):
                    values_with_source.append({"source": i, "value": str(val)})
            winner = golden.get(field)
            field_sources[field] = {
                "winning_value": str(winner) if is_filled(winner) else None,
                "candidates": values_with_source,
                "strategy": self._find_rule(field).strategy,
            }

        return {
            "golden_record": {k: v for k, v in golden.items() if not str(k).startswith("_")},
            "field_sources": field_sources,
            "source_records": len(records),
        }

    def _apply_strategy(self, values: list, strategy: str):
        """Apply survivorship strategy to select winning value. The winner keeps its own type."""
        if not values:
            return None

        if strategy in ("highest", "lowest") and not all(_is_number(v) for v in values):
            # These only make sense for numbers. Text falls back to the default.
            strategy = self.default_strategy if self.default_strategy not in ("highest", "lowest") else "most_complete"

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
            return max(values, key=float)

        elif strategy == "lowest":
            return min(values, key=float)

        elif strategy == "most_common":
            counts = Counter(str(v) for v in values)
            winner = counts.most_common(1)[0][0]
            return next(v for v in values if str(v) == winner)

        elif strategy == "first":
            return values[0]

        elif strategy == "last":
            return values[-1]

        return values[0]

    def _find_rule(self, field: str) -> SurvivorshipRule:
        """Find the rule for a field.

        An exact name wins. Otherwise a rule applies when its name is the last
        word of the field: "icp_score" uses the "score" rule and "job_title"
        the "title" rule, but "lead_score_reason" does not use "score".
        """
        if field in self.field_rules:
            return self.field_rules[field]
        words = [w for w in str(field).lower().replace("-", "_").replace(" ", "_").split("_") if w]
        if words:
            for key, rule in self.field_rules.items():
                if str(key).lower() == words[-1]:
                    return rule
        return SurvivorshipRule(field, self.default_strategy)

    def _cluster_pairs(self, pairs: list[tuple[int, int]], n: int) -> list[list[int]]:
        """Convert pairs of row positions into clusters using union-find."""
        parent = list(range(n))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)

        for a, b in pairs:
            if isinstance(a, int) and isinstance(b, int) and 0 <= a < n and 0 <= b < n:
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
