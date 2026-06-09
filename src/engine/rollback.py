"""Undo/rollback capability — reverse operations within a time window."""

from __future__ import annotations

import copy
import hashlib
import json
from datetime import datetime

import pandas as pd


class Snapshot:
    """A point-in-time snapshot of a DataFrame."""

    def __init__(self, df: pd.DataFrame, operation: str, metadata: dict = None):
        self.id = hashlib.md5(f"{datetime.now().isoformat()}-{operation}".encode()).hexdigest()[:12]
        self.timestamp = datetime.now().isoformat()
        self.operation = operation
        self.row_count = len(df)
        self.col_count = len(df.columns)
        self.columns = list(df.columns)
        self.metadata = metadata or {}
        # Store compact representation
        self._data = df.to_dict(orient="records")

    def restore(self) -> pd.DataFrame:
        """Restore the DataFrame from this snapshot."""
        return pd.DataFrame(self._data)

    def to_summary(self) -> dict:
        return {
            "id": self.id,
            "timestamp": self.timestamp,
            "operation": self.operation,
            "row_count": self.row_count,
            "col_count": self.col_count,
            "metadata": self.metadata,
        }


class RollbackManager:
    """Manages operation history and enables undo/rollback.

    Keeps up to `max_snapshots` snapshots per session (default 20).
    """

    def __init__(self, max_snapshots: int = 20):
        self.max_snapshots = max_snapshots
        self.history: list[Snapshot] = []
        self._current_index: int = -1

    def save(self, df: pd.DataFrame, operation: str, metadata: dict = None) -> str:
        """Save a snapshot before an operation. Returns snapshot ID."""
        # If we've rolled back and then do a new operation, discard forward history
        if self._current_index < len(self.history) - 1:
            self.history = self.history[:self._current_index + 1]

        snapshot = Snapshot(df, operation, metadata)
        self.history.append(snapshot)
        self._current_index = len(self.history) - 1

        # Trim oldest if over limit
        if len(self.history) > self.max_snapshots:
            self.history = self.history[-self.max_snapshots:]
            self._current_index = len(self.history) - 1

        return snapshot.id

    def undo(self) -> tuple[pd.DataFrame | None, dict]:
        """Undo the last operation. Returns (restored_df, info) or (None, error)."""
        if self._current_index <= 0:
            return None, {"error": "Nothing to undo — at oldest snapshot"}

        self._current_index -= 1
        snapshot = self.history[self._current_index]
        return snapshot.restore(), {
            "restored_to": snapshot.id,
            "operation_undone": self.history[self._current_index + 1].operation,
            "timestamp": snapshot.timestamp,
            "row_count": snapshot.row_count,
            "col_count": snapshot.col_count,
        }

    def redo(self) -> tuple[pd.DataFrame | None, dict]:
        """Redo a previously undone operation."""
        if self._current_index >= len(self.history) - 1:
            return None, {"error": "Nothing to redo — at newest snapshot"}

        self._current_index += 1
        snapshot = self.history[self._current_index]
        return snapshot.restore(), {
            "restored_to": snapshot.id,
            "operation_redone": snapshot.operation,
            "timestamp": snapshot.timestamp,
            "row_count": snapshot.row_count,
            "col_count": snapshot.col_count,
        }

    def rollback_to(self, snapshot_id: str) -> tuple[pd.DataFrame | None, dict]:
        """Rollback to a specific snapshot by ID."""
        for idx, snapshot in enumerate(self.history):
            if snapshot.id == snapshot_id:
                self._current_index = idx
                return snapshot.restore(), {
                    "restored_to": snapshot.id,
                    "operation": snapshot.operation,
                    "timestamp": snapshot.timestamp,
                    "row_count": snapshot.row_count,
                    "col_count": snapshot.col_count,
                    "operations_undone": len(self.history) - 1 - idx,
                }
        return None, {"error": f"Snapshot '{snapshot_id}' not found"}

    def get_history(self) -> list[dict]:
        """Get the full operation history."""
        return [
            {**s.to_summary(), "is_current": i == self._current_index}
            for i, s in enumerate(self.history)
        ]

    def get_diff(self, from_id: str = None, to_id: str = None) -> dict:
        """Get a diff between two snapshots (or current vs previous)."""
        if from_id is None and to_id is None:
            if len(self.history) < 2:
                return {"error": "Need at least 2 snapshots for diff"}
            from_snap = self.history[-2]
            to_snap = self.history[-1]
        else:
            from_snap = next((s for s in self.history if s.id == from_id), None)
            to_snap = next((s for s in self.history if s.id == to_id), None)
            if not from_snap or not to_snap:
                return {"error": "Snapshot not found"}

        diff = {
            "from": {"id": from_snap.id, "operation": from_snap.operation, "timestamp": from_snap.timestamp},
            "to": {"id": to_snap.id, "operation": to_snap.operation, "timestamp": to_snap.timestamp},
            "row_change": to_snap.row_count - from_snap.row_count,
            "col_change": to_snap.col_count - from_snap.col_count,
            "columns_added": [c for c in to_snap.columns if c not in from_snap.columns],
            "columns_removed": [c for c in from_snap.columns if c not in to_snap.columns],
        }

        return diff

    @property
    def can_undo(self) -> bool:
        return self._current_index > 0

    @property
    def can_redo(self) -> bool:
        return self._current_index < len(self.history) - 1

    @property
    def snapshot_count(self) -> int:
        return len(self.history)


def compute_before_after(before_df: pd.DataFrame, after_df: pd.DataFrame) -> dict:
    """Compute a before/after preview of changes between two DataFrames."""
    changes = {
        "rows_before": len(before_df),
        "rows_after": len(after_df),
        "cols_before": len(before_df.columns),
        "cols_after": len(after_df.columns),
        "columns_added": [c for c in after_df.columns if c not in before_df.columns],
        "columns_removed": [c for c in before_df.columns if c not in after_df.columns],
        "row_change": len(after_df) - len(before_df),
        "field_changes": 0,
    }

    # Count field-level changes for shared columns
    shared_cols = [c for c in before_df.columns if c in after_df.columns]
    min_rows = min(len(before_df), len(after_df))

    field_changes = 0
    changed_columns = {}

    for col in shared_cols:
        if min_rows == 0:
            break
        before_vals = before_df[col].iloc[:min_rows].reset_index(drop=True)
        after_vals = after_df[col].iloc[:min_rows].reset_index(drop=True)

        # Compare, handling NaN
        try:
            diffs = (before_vals != after_vals) & ~(before_vals.isna() & after_vals.isna())
            n_changed = int(diffs.sum())
            if n_changed > 0:
                field_changes += n_changed
                changed_columns[col] = n_changed
        except (TypeError, ValueError):
            pass

    changes["field_changes"] = field_changes
    changes["changed_columns"] = changed_columns

    # Sample of changes (first 5 rows with differences)
    if shared_cols and min_rows > 0:
        sample_changes = []
        for idx in range(min(min_rows, 50)):
            row_diffs = {}
            for col in shared_cols:
                try:
                    bv = before_df[col].iloc[idx]
                    av = after_df[col].iloc[idx]
                    if pd.notna(bv) or pd.notna(av):
                        if bv != av and not (pd.isna(bv) and pd.isna(av)):
                            row_diffs[col] = {"before": str(bv) if pd.notna(bv) else None, "after": str(av) if pd.notna(av) else None}
                except (IndexError, TypeError):
                    pass
            if row_diffs and len(sample_changes) < 5:
                sample_changes.append({"row": idx, "changes": row_diffs})
        changes["sample_changes"] = sample_changes

    return changes
