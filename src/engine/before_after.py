"""Before/after preview: a summary of what an operation changed.

Rows are matched on their index labels when both frames have unique labels,
so a dropped or added row does not shift every later row. Otherwise rows are
matched by position. Approving or rejecting a preview only records the
decision: this module applies nothing to any data.
"""

from __future__ import annotations

from datetime import datetime
from numbers import Number

import pandas as pd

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
    """A cell as shown in the sample: missing stays None, never the text "nan"."""
    return None if _is_missing(value) else str(value)[:100]


def _label(label):
    if isinstance(label, bool):
        return str(label)
    if hasattr(label, "item"):
        label = label.item()
    return label if isinstance(label, (int, str)) else str(label)


class BeforeAfterPreview:
    """Builds and stores change previews. It does not apply or undo changes."""

    def __init__(self):
        self.previews: dict[str, dict] = {}

    def create_preview(self, preview_id: str, df_before: pd.DataFrame,
                       df_after: pd.DataFrame, operation: str) -> dict:
        """Create a before/after preview of changes."""
        changes = self._compute_changes(df_before, df_after)
        before_cols = [str(c) for c in df_before.columns]
        after_cols = [str(c) for c in df_after.columns]

        preview = {
            "id": preview_id,
            "operation": operation,
            "created_at": datetime.now().isoformat(),
            "summary": {
                "total_records_before": len(df_before),
                "total_records_after": len(df_after),
                "records_added": changes["records_added"],
                "records_removed": changes["records_removed"],
                "columns_before": len(df_before.columns),
                "columns_after": len(df_after.columns),
                "columns_added": [c for c in after_cols if c not in set(before_cols)],
                "columns_removed": [c for c in before_cols if c not in set(after_cols)],
                "cells_changed": changes["cells_changed"],
                "fields_affected": changes["fields_affected"],
                "rows_matched_by": changes["rows_matched_by"],
            },
            "sample_changes": changes["sample_changes"][:20],
            "status": "pending",
        }

        self.previews[preview_id] = preview
        return preview

    def get_preview(self, preview_id: str) -> dict | None:
        return self.previews.get(preview_id)

    def approve_preview(self, preview_id: str) -> dict:
        """Mark a preview as approved. Only the status changes: no data is touched."""
        if preview_id not in self.previews:
            return {"error": "Preview not found"}
        self.previews[preview_id]["status"] = "approved"
        self.previews[preview_id]["approved_at"] = datetime.now().isoformat()
        return {"status": "approved", "preview_id": preview_id}

    def reject_preview(self, preview_id: str) -> dict:
        """Mark a preview as rejected. Only the status changes: nothing is undone."""
        if preview_id not in self.previews:
            return {"error": "Preview not found"}
        self.previews[preview_id]["status"] = "rejected"
        return {"status": "rejected", "preview_id": preview_id}

    def list_previews(self) -> list[dict]:
        return [
            {"id": p["id"], "operation": p["operation"], "status": p["status"],
             "created_at": p["created_at"]}
            for p in self.previews.values()
        ]

    def _compute_changes(self, df_before: pd.DataFrame, df_after: pd.DataFrame) -> dict:
        """Compute detailed changes between two DataFrames.

        A cell counts as changed when its value differs. Missing against
        missing is not a change, and neither is 1 against 1.0.
        """
        cells_changed = 0
        fields_affected = []
        sample_changes = []

        by_label = bool(df_before.index.is_unique and df_after.index.is_unique)
        if by_label:
            in_after = df_after.index.isin(df_before.index)
            in_before = df_before.index.isin(df_after.index)
            before_rows = df_before[in_before]
            after_rows = df_after.reindex(before_rows.index)
            row_names = [_label(label) for label in before_rows.index]
            records_added = int((~in_after).sum())
            records_removed = int((~in_before).sum())
        else:
            min_rows = min(len(df_before), len(df_after))
            before_rows = df_before.iloc[:min_rows]
            after_rows = df_after.iloc[:min_rows]
            row_names = list(range(min_rows))
            records_added = max(0, len(df_after) - len(df_before))
            records_removed = max(0, len(df_before) - len(df_after))

        # Only compare columns present in both frames, in their original order
        after_columns = set(df_after.columns)
        common_cols = [c for c in df_before.columns if c in after_columns]

        for col in common_cols:
            before_vals = before_rows[col]
            after_vals = after_rows[col]
            if isinstance(before_vals, pd.DataFrame) or isinstance(after_vals, pd.DataFrame):
                continue  # repeated column name: no single value to compare

            before_keys = before_vals.map(_cell_key).to_numpy(dtype=object)
            after_keys = after_vals.map(_cell_key).to_numpy(dtype=object)
            changed = (before_keys != after_keys).nonzero()[0]
            if len(changed) == 0:
                continue

            cells_changed += int(len(changed))
            fields_affected.append(str(col))
            for position in changed[: max(0, 20 - len(sample_changes))]:
                sample_changes.append({
                    "row": row_names[position],
                    "column": str(col),
                    "before": _shown(before_vals.iloc[position]),
                    "after": _shown(after_vals.iloc[position]),
                })

        return {
            "cells_changed": cells_changed,
            "fields_affected": fields_affected,
            "sample_changes": sample_changes,
            "records_added": records_added,
            "records_removed": records_removed,
            "rows_matched_by": "index_label" if by_label else "position",
        }
