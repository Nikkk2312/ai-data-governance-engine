"""Field-level change history — track every change to every field for full auditability."""

from __future__ import annotations

from datetime import datetime
from collections import defaultdict

import pandas as pd


class FieldChange:
    """A single field-level change."""

    def __init__(self, record_id: str, field: str, old_value, new_value,
                 source: str = "system", user: str = "auto"):
        self.record_id = record_id
        self.field = field
        self.old_value = old_value
        self.new_value = new_value
        self.source = source
        self.user = user
        self.timestamp = datetime.now().isoformat()

    def to_dict(self) -> dict:
        return {
            "record_id": self.record_id,
            "field": self.field,
            "old_value": str(self.old_value) if self.old_value is not None else None,
            "new_value": str(self.new_value) if self.new_value is not None else None,
            "source": self.source,
            "user": self.user,
            "timestamp": self.timestamp,
        }


class FieldHistoryTracker:
    """Tracks field-level changes across all records."""

    def __init__(self, max_history: int = 50000):
        self.changes: list[FieldChange] = []
        self.max_history = max_history

    def track_changes(self, df_before: pd.DataFrame, df_after: pd.DataFrame,
                      source: str = "operation", id_col: str = None) -> dict:
        """Compare two DataFrames and record all field-level changes."""
        if id_col is None:
            # Try to find an ID column
            for col in df_before.columns:
                if "email" in col.lower() or "id" in col.lower():
                    id_col = col
                    break

        changes_recorded = 0
        fields_changed = defaultdict(int)

        common_cols = set(df_before.columns) & set(df_after.columns)
        common_idx = df_before.index.intersection(df_after.index)

        for idx in common_idx:
            record_id = str(df_before.at[idx, id_col]) if id_col and id_col in df_before.columns else str(idx)

            for col in common_cols:
                old_val = df_before.at[idx, col]
                new_val = df_after.at[idx, col]

                # Compare (handle NaN)
                if pd.isna(old_val) and pd.isna(new_val):
                    continue
                if str(old_val) != str(new_val):
                    change = FieldChange(record_id, col, old_val, new_val, source)
                    self.changes.append(change)
                    changes_recorded += 1
                    fields_changed[col] += 1

        # Trim if over capacity
        if len(self.changes) > self.max_history:
            self.changes = self.changes[-self.max_history:]

        return {
            "changes_recorded": changes_recorded,
            "fields_changed": dict(fields_changed),
            "records_affected": len(common_idx),
            "source": source,
            "timestamp": datetime.now().isoformat(),
        }

    def get_record_history(self, record_id: str) -> list[dict]:
        """Get all changes for a specific record."""
        return [c.to_dict() for c in self.changes if c.record_id == record_id]

    def get_field_history(self, field: str, limit: int = 50) -> list[dict]:
        """Get all changes for a specific field."""
        field_changes = [c.to_dict() for c in self.changes if c.field == field]
        return field_changes[-limit:]

    def get_recent_changes(self, limit: int = 100) -> list[dict]:
        """Get most recent changes."""
        return [c.to_dict() for c in self.changes[-limit:]]

    def get_stats(self) -> dict:
        """Get tracking statistics."""
        if not self.changes:
            return {"total_changes": 0, "fields_tracked": 0, "records_tracked": 0}

        fields = defaultdict(int)
        records = set()
        sources = defaultdict(int)

        for c in self.changes:
            fields[c.field] += 1
            records.add(c.record_id)
            sources[c.source] += 1

        return {
            "total_changes": len(self.changes),
            "fields_tracked": len(fields),
            "records_tracked": len(records),
            "top_changed_fields": dict(sorted(fields.items(), key=lambda x: -x[1])[:10]),
            "by_source": dict(sources),
            "capacity_used": round(len(self.changes) / self.max_history, 3),
            "oldest": self.changes[0].timestamp if self.changes else None,
            "newest": self.changes[-1].timestamp if self.changes else None,
        }

    def revert_field(self, record_id: str, field: str) -> dict | None:
        """Get the previous value for a field on a record (for revert operations)."""
        history = [c for c in self.changes if c.record_id == record_id and c.field == field]
        if not history:
            return None

        latest = history[-1]
        return {
            "record_id": record_id,
            "field": field,
            "current_value": str(latest.new_value),
            "previous_value": str(latest.old_value),
            "changed_at": latest.timestamp,
            "source": latest.source,
        }
