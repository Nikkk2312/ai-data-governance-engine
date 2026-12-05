"""Undo/rollback capability: keep snapshots of a DataFrame and step between them."""

from __future__ import annotations

import uuid
from datetime import datetime

import pandas as pd


def _index_label(idx):
    """An index label as a plain value: a whole number stays a number, anything else becomes text."""
    try:
        if isinstance(idx, bool):
            return str(idx)
        if float(idx) == int(idx):
            return int(idx)
    except (TypeError, ValueError, OverflowError):
        pass
    return str(idx)


def _missing(value) -> bool:
    """True for None, NaN and NaT. A list or other container is never missing."""
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


class Snapshot:
    """A point-in-time snapshot of a DataFrame."""

    def __init__(self, df: pd.DataFrame, operation: str, metadata: dict = None):
        self.id = uuid.uuid4().hex[:12]
        self.timestamp = datetime.now().isoformat()
        self.operation = operation
        self.row_count = len(df)
        self.col_count = len(df.columns)
        self.columns = list(df.columns)
        self.metadata = metadata or {}
        # A full copy: index labels, column order and column types all come back on restore
        self._frame = df.copy()

    @property
    def _data(self) -> list[dict]:
        """The snapshot as a list of row dicts."""
        return self._frame.to_dict(orient="records")

    def restore(self) -> pd.DataFrame:
        """Restore the DataFrame from this snapshot."""
        return self._frame.copy()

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

    Keeps up to `max_snapshots` snapshots per session (default 20). Saving a
    frame that is identical to the current snapshot adds nothing, so a caller
    may save both before and after each operation and one undo still steps
    back exactly one change.
    """

    def __init__(self, max_snapshots: int = 20):
        self.max_snapshots = max_snapshots
        self.history: list[Snapshot] = []
        self._current_index: int = -1

    def save(self, df: pd.DataFrame, operation: str, metadata: dict = None) -> str:
        """Save a snapshot of the data. Returns the snapshot ID.

        When the data equals the current snapshot, no new snapshot is added
        and the current snapshot's ID is returned.
        """
        if 0 <= self._current_index < len(self.history):
            current = self.history[self._current_index]
            try:
                if df.equals(current._frame):
                    return current.id
            except (TypeError, ValueError):
                pass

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
            return None, {"error": "Nothing to undo: already at the oldest snapshot"}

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
            return None, {"error": "Nothing to redo: already at the newest snapshot"}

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


def _aligned(before_df: pd.DataFrame, after_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """The rows both frames share, in the same order, and how they were matched.

    Rows are matched by index label when both indexes hold each label once.
    Otherwise they are matched by position.
    """
    if before_df.index.is_unique and after_df.index.is_unique:
        shared = before_df.index.intersection(after_df.index)
        return before_df.loc[shared], after_df.loc[shared], "index_label"
    rows = min(len(before_df), len(after_df))
    return before_df.iloc[:rows], after_df.iloc[:rows], "position"


def compute_before_after(before_df: pd.DataFrame, after_df: pd.DataFrame) -> dict:
    """Compute a before/after preview of changes between two DataFrames.

    Rows are compared by index label, so a removed row does not make every
    later row look changed. When an index holds repeated labels the rows are
    compared by position instead (see ``compared_by``).
    """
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

    before_rows, after_rows, compared_by = _aligned(before_df, after_df)
    changes["compared_by"] = compared_by
    changes["rows_compared"] = len(before_rows)
    changes["rows_removed"] = len(before_df) - len(before_rows)
    changes["rows_added"] = len(after_df) - len(after_rows)

    # Count field-level changes for shared columns
    shared_cols = [c for c in before_df.columns if c in after_df.columns]

    field_changes = 0
    changed_columns = {}
    changed_mask = pd.Series(False, index=range(len(before_rows)))

    for col in shared_cols:
        if len(before_rows) == 0:
            break
        before_vals = before_rows[col].reset_index(drop=True)
        after_vals = after_rows[col].reset_index(drop=True)
        if isinstance(before_vals, pd.DataFrame) or isinstance(after_vals, pd.DataFrame):
            continue  # a repeated column name cannot be compared value by value

        # Compare, handling NaN: two missing values are not a change
        try:
            before_missing, after_missing = before_vals.isna(), after_vals.isna()
            left = before_vals.astype(object).where(~before_missing, None)
            right = after_vals.astype(object).where(~after_missing, None)
            diffs = (left != right).astype(bool) & ~(before_missing & after_missing)
            n_changed = int(diffs.sum())
            if n_changed > 0:
                field_changes += n_changed
                changed_columns[col] = n_changed
                changed_mask = changed_mask | diffs
        except (TypeError, ValueError):
            pass

    changes["field_changes"] = field_changes
    changes["changed_columns"] = changed_columns

    # Sample of changes (the first 5 rows with differences)
    if shared_cols and len(before_rows) > 0:
        sample_changes = []
        for position in [p for p, changed in enumerate(changed_mask) if changed][:5]:
            row_diffs = {}
            for col in changed_columns:
                bv = before_rows[col].iloc[position]
                av = after_rows[col].iloc[position]
                b_missing, a_missing = _missing(bv), _missing(av)
                if b_missing and a_missing:
                    continue
                try:
                    same = bool(bv == av)
                except (TypeError, ValueError):
                    same = False
                if b_missing or a_missing or not same:
                    row_diffs[col] = {"before": None if b_missing else str(bv), "after": None if a_missing else str(av)}
            if row_diffs:
                label = before_rows.index[position] if compared_by == "index_label" else position
                sample_changes.append({"row": _index_label(label), "changes": row_diffs})
        changes["sample_changes"] = sample_changes

    return changes
