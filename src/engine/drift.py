"""Schema drift detection: report added, removed and changed columns between two snapshots."""

from __future__ import annotations

from datetime import datetime

import pandas as pd


def _unique_count(series: pd.Series) -> int:
    try:
        return int(series.nunique())
    except TypeError:  # cells that cannot be hashed, such as lists
        return int(series.dropna().map(str).nunique())


class SchemaSnapshot:
    """Captures the schema (columns, types, stats) of a DataFrame at a point in time."""

    def __init__(self, df: pd.DataFrame, label: str = ""):
        self.label = label
        self.captured_at = datetime.now().isoformat()
        self.row_count = len(df)
        self.columns = {}
        for position, col in enumerate(df.columns):
            if col in self.columns:
                continue  # repeated column name: the first one is kept
            series = df.iloc[:, position]
            filled = series.dropna()
            self.columns[col] = {
                "dtype": str(series.dtype),
                # 0.0 for a column with no rows: there is nothing missing, and NaN is not valid JSON
                "null_rate": round(float(series.isna().sum()) / len(series), 4) if len(series) else 0.0,
                "unique_count": _unique_count(series),
                "sample": str(filled.iloc[0]) if len(filled) else None,
            }

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "captured_at": self.captured_at,
            "row_count": self.row_count,
            "column_count": len(self.columns),
            "columns": self.columns,
        }


class DriftDetector:
    """Detects schema drift between two snapshots or DataFrames."""

    def __init__(self):
        self.snapshots: list[SchemaSnapshot] = []

    def capture(self, df: pd.DataFrame, label: str = "") -> SchemaSnapshot:
        """Capture a schema snapshot."""
        snapshot = SchemaSnapshot(df, label)
        self.snapshots.append(snapshot)
        return snapshot

    def detect_drift(self, current_df: pd.DataFrame,
                     baseline: SchemaSnapshot = None, label: str = None) -> dict:
        """Detect schema drift between current DataFrame and a baseline snapshot.

        The baseline is, in this order: the snapshot passed in, the newest
        captured snapshot with the given ``label``, or the newest captured
        snapshot.
        """
        if baseline is None:
            if not self.snapshots:
                return {"status": "no_baseline", "message": "No baseline snapshot available"}
            if label is not None:
                labelled = [s for s in self.snapshots if s.label == label]
                if not labelled:
                    return {"status": "no_baseline", "message": f"No snapshot with the label {label!r}"}
                baseline = labelled[-1]
            else:
                baseline = self.snapshots[-1]

        current = SchemaSnapshot(current_df, "current")
        return self._compare(baseline, current)

    def detect_drift_between(self, df_before: pd.DataFrame,
                             df_after: pd.DataFrame) -> dict:
        """Detect drift between two DataFrames."""
        before = SchemaSnapshot(df_before, "before")
        after = SchemaSnapshot(df_after, "after")
        return self._compare(before, after)

    def _compare(self, before: SchemaSnapshot, after: SchemaSnapshot) -> dict:
        """Compare two snapshots and report differences."""
        added = [col for col in after.columns if col not in before.columns]
        removed = [col for col in before.columns if col not in after.columns]
        shared = [col for col in before.columns if col in after.columns]

        type_changes = []
        null_rate_changes = []
        cardinality_changes = []

        for col in shared:
            b = before.columns[col]
            a = after.columns[col]

            # Type change
            if b["dtype"] != a["dtype"]:
                type_changes.append({
                    "column": col,
                    "before": b["dtype"],
                    "after": a["dtype"],
                    "severity": "high",
                })

            # Null rate change (> 10% shift)
            null_diff = a["null_rate"] - b["null_rate"]
            if abs(null_diff) > 0.1:
                null_rate_changes.append({
                    "column": col,
                    "before": b["null_rate"],
                    "after": a["null_rate"],
                    "change": round(null_diff, 4),
                    "severity": "high" if abs(null_diff) > 0.3 else "medium",
                })

            # Cardinality change (> 50% shift)
            if b["unique_count"] > 0:
                card_ratio = a["unique_count"] / b["unique_count"]
                if card_ratio < 0.5 or card_ratio > 2.0:
                    cardinality_changes.append({
                        "column": col,
                        "before": b["unique_count"],
                        "after": a["unique_count"],
                        "ratio": round(card_ratio, 2),
                        "severity": "medium",
                    })

        # Volume change
        volume_change = None
        if before.row_count > 0:
            ratio = after.row_count / before.row_count
            if ratio < 0.5 or ratio > 2.0:
                volume_change = {
                    "before": before.row_count,
                    "after": after.row_count,
                    "ratio": round(ratio, 2),
                    "severity": "high" if ratio < 0.3 or ratio > 3.0 else "medium",
                }

        # Every kind of change listed below counts, so has_drift and total_issues always agree.
        total_issues = (len(added) + len(removed) + len(type_changes) +
                        len(null_rate_changes) + len(cardinality_changes) +
                        (1 if volume_change else 0))
        has_drift = total_issues > 0

        return {
            "has_drift": has_drift,
            "severity": "high" if (removed or type_changes or volume_change) else
                       "medium" if (added or null_rate_changes or cardinality_changes) else "low",
            "total_issues": total_issues,
            "columns_added": sorted(added, key=str),
            "columns_removed": sorted(removed, key=str),
            "type_changes": type_changes,
            "null_rate_changes": null_rate_changes,
            "cardinality_changes": cardinality_changes,
            "volume_change": volume_change,
            "baseline_label": before.label,
            "baseline_captured": before.captured_at,
        }

    def get_history(self) -> list[dict]:
        """Get all captured snapshots."""
        return [s.to_dict() for s in self.snapshots]
