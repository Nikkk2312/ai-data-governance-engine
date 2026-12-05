"""Field-level change history: record what changed between two versions of the data.

Changed cells, new and removed columns, and added and removed rows are all
recorded. The history lives in memory, up to ``max_history`` entries. This
module only records: it does not undo anything.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from numbers import Number

import pandas as pd

from engine.columns import is_filled, primary_email_column

# Field name used for entries about a whole row being added or removed.
RECORD_FIELD = "_record"

_ID_NAMES = ("id", "record_id", "contact_id", "lead_id", "account_id", "uuid", "guid")
_MISSING = "\x00missing"


def _is_missing(value) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _cell_key(value) -> str:
    """One comparable form per value: 1 and 1.0 are the same, a missing cell is its own thing."""
    if _is_missing(value):
        return _MISSING
    if isinstance(value, Number) and not isinstance(value, bool):
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return str(value)
        return str(int(number)) if number.is_integer() else repr(number)
    return str(value)


def _shown(value):
    """A value as stored in the history: missing stays None, never the text "nan"."""
    return None if _is_missing(value) else str(value)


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
            "old_value": _shown(self.old_value),
            "new_value": _shown(self.new_value),
            "source": self.source,
            "user": self.user,
            "timestamp": self.timestamp,
        }


def _find_id_column(df: pd.DataFrame):
    """The column that names a record: an id column by exact name, else the email column."""
    by_name = {str(c).lower(): c for c in reversed(list(df.columns))}
    for name in _ID_NAMES:
        if name in by_name:
            return by_name[name]
    return primary_email_column(df, prefer_normalized=False)


class FieldHistoryTracker:
    """Tracks field-level changes across all records."""

    def __init__(self, max_history: int = 50000):
        self.changes: list[FieldChange] = []
        self.max_history = max_history

    def track_changes(self, df_before: pd.DataFrame, df_after: pd.DataFrame,
                      source: str = "operation", id_col: str = None) -> dict:
        """Compare two DataFrames and record all field-level changes.

        Rows are matched on their index labels (by position when a frame has
        repeated labels). A change of type only, such as 1 to 1.0, is not a
        change. "records_affected" is the number of rows that changed.
        """
        if id_col is None:
            id_col = _find_id_column(df_before)

        def record_ids(frame: pd.DataFrame) -> list[str]:
            labels = [str(label) for label in frame.index]
            if id_col is None or id_col not in frame.columns:
                return labels
            return [str(value) if is_filled(value) else label
                    for value, label in zip(frame[id_col], labels)]

        by_label = bool(df_before.index.is_unique and df_after.index.is_unique)
        if by_label:
            in_after = df_before.index.isin(df_after.index)
            in_before = df_after.index.isin(df_before.index)
            before_rows = df_before[in_after]
            after_rows = df_after.reindex(before_rows.index)
            removed_rows = df_before[~in_after]
            added_rows = df_after[~in_before]
        else:
            shared = min(len(df_before), len(df_after))
            before_rows = df_before.iloc[:shared]
            after_rows = df_after.iloc[:shared]
            removed_rows = df_before.iloc[shared:]
            added_rows = df_after.iloc[shared:]

        ids = record_ids(before_rows)
        changes_recorded = 0
        fields_changed = defaultdict(int)
        rows_changed: set[int] = set()

        def record(position: int, col, old_val, new_val) -> None:
            nonlocal changes_recorded
            self.changes.append(FieldChange(ids[position], col, old_val, new_val, source))
            changes_recorded += 1
            fields_changed[col] += 1
            rows_changed.add(position)

        before_cols = list(df_before.columns)
        after_cols = list(df_after.columns)
        after_set, before_set = set(after_cols), set(before_cols)

        for col in before_cols:
            if col not in after_set:
                continue
            old_values = before_rows[col]
            new_values = after_rows[col]
            if isinstance(old_values, pd.DataFrame) or isinstance(new_values, pd.DataFrame):
                continue  # repeated column name: no single value to compare
            old_keys = old_values.map(_cell_key).to_numpy(dtype=object)
            new_keys = new_values.map(_cell_key).to_numpy(dtype=object)
            for position in (old_keys != new_keys).nonzero()[0]:
                record(int(position), col, old_values.iloc[position], new_values.iloc[position])

        columns_added = [c for c in after_cols if c not in before_set]
        columns_removed = [c for c in before_cols if c not in after_set]
        for col in columns_added:
            for position, value in enumerate(after_rows[col]):
                if not _is_missing(value):
                    record(position, col, None, value)
        for col in columns_removed:
            for position, value in enumerate(before_rows[col]):
                if not _is_missing(value):
                    record(position, col, value, None)

        for record_id in record_ids(removed_rows):
            self.changes.append(FieldChange(record_id, RECORD_FIELD, "present", None, source))
        for record_id in record_ids(added_rows):
            self.changes.append(FieldChange(record_id, RECORD_FIELD, None, "present", source))
        changes_recorded += len(removed_rows) + len(added_rows)

        # Trim if over capacity
        if len(self.changes) > self.max_history:
            self.changes = self.changes[-self.max_history:]

        return {
            "changes_recorded": changes_recorded,
            "fields_changed": {str(k): v for k, v in fields_changed.items()},
            "records_affected": len(rows_changed),
            "records_compared": len(before_rows),
            "records_added": len(added_rows),
            "records_removed": len(removed_rows),
            "columns_added": [str(c) for c in columns_added],
            "columns_removed": [str(c) for c in columns_removed],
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
            "top_changed_fields": {str(k): v for k, v in sorted(fields.items(), key=lambda x: -x[1])[:10]},
            "by_source": dict(sources),
            "capacity_used": round(len(self.changes) / self.max_history, 3) if self.max_history else 0,
            "oldest": self.changes[0].timestamp if self.changes else None,
            "newest": self.changes[-1].timestamp if self.changes else None,
        }

    def revert_field(self, record_id: str, field: str) -> dict | None:
        """Look up the value a field had before its latest recorded change.

        This only reports the previous value. It does not change any data:
        the caller has to write the value back ("applied" is always False).
        """
        history = [c for c in self.changes if c.record_id == record_id and c.field == field]
        if not history:
            return None

        latest = history[-1]
        return {
            "record_id": record_id,
            "field": field,
            "current_value": _shown(latest.new_value),
            "previous_value": _shown(latest.old_value),
            "changed_at": latest.timestamp,
            "source": latest.source,
            "applied": False,
        }
