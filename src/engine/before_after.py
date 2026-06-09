"""Before/after preview — show changes before committing."""

from __future__ import annotations

from datetime import datetime

import pandas as pd


class BeforeAfterPreview:
    """Preview changes before applying them to data."""

    def __init__(self):
        self.previews: dict[str, dict] = {}

    def create_preview(self, preview_id: str, df_before: pd.DataFrame,
                       df_after: pd.DataFrame, operation: str) -> dict:
        """Create a before/after preview of changes."""
        changes = self._compute_changes(df_before, df_after)

        preview = {
            "id": preview_id,
            "operation": operation,
            "created_at": datetime.now().isoformat(),
            "summary": {
                "total_records_before": len(df_before),
                "total_records_after": len(df_after),
                "records_added": max(0, len(df_after) - len(df_before)),
                "records_removed": max(0, len(df_before) - len(df_after)),
                "columns_before": len(df_before.columns),
                "columns_after": len(df_after.columns),
                "columns_added": list(set(df_after.columns) - set(df_before.columns)),
                "columns_removed": list(set(df_before.columns) - set(df_after.columns)),
                "cells_changed": changes["cells_changed"],
                "fields_affected": changes["fields_affected"],
            },
            "sample_changes": changes["sample_changes"][:20],
            "status": "pending",
        }

        self.previews[preview_id] = preview
        return preview

    def get_preview(self, preview_id: str) -> dict | None:
        return self.previews.get(preview_id)

    def approve_preview(self, preview_id: str) -> dict:
        """Mark a preview as approved."""
        if preview_id not in self.previews:
            return {"error": "Preview not found"}
        self.previews[preview_id]["status"] = "approved"
        self.previews[preview_id]["approved_at"] = datetime.now().isoformat()
        return {"status": "approved", "preview_id": preview_id}

    def reject_preview(self, preview_id: str) -> dict:
        """Mark a preview as rejected."""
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
        """Compute detailed changes between two DataFrames."""
        cells_changed = 0
        fields_affected = set()
        sample_changes = []

        # Only compare common columns and rows
        common_cols = list(set(df_before.columns) & set(df_after.columns))
        min_rows = min(len(df_before), len(df_after))

        for col in common_cols:
            before_vals = df_before[col].iloc[:min_rows].reset_index(drop=True)
            after_vals = df_after[col].iloc[:min_rows].reset_index(drop=True)

            for i in range(min_rows):
                bv = before_vals.iloc[i]
                av = after_vals.iloc[i]
                if str(bv) != str(av):
                    cells_changed += 1
                    fields_affected.add(col)
                    if len(sample_changes) < 20:
                        sample_changes.append({
                            "row": i,
                            "column": col,
                            "before": str(bv)[:100],
                            "after": str(av)[:100],
                        })

        return {
            "cells_changed": cells_changed,
            "fields_affected": list(fields_affected),
            "sample_changes": sample_changes,
        }
