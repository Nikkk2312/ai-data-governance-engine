"""Audit log — tracks every mutation with field, old/new value, source, confidence, timestamp."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


class AuditLog:
    """In-memory audit log that can be exported to CSV/JSON for persistence."""

    def __init__(self):
        self.entries: list[dict] = []

    def log(
        self,
        record_idx: int,
        field: str,
        old_value,
        new_value,
        change_type: str,
        source: str = "system",
        confidence: float = 1.0,
        actor: str = "system",
    ):
        """Record a single field mutation."""
        if old_value == new_value:
            return  # No change, skip

        self.entries.append({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "record_idx": record_idx,
            "field": field,
            "old_value": str(old_value) if old_value is not None else None,
            "new_value": str(new_value) if new_value is not None else None,
            "change_type": change_type,
            "source": source,
            "confidence": confidence,
            "actor": actor,
        })

    def log_normalization(self, record_idx: int, field: str, old_value, new_value):
        """Convenience: log a normalization change."""
        self.log(record_idx, field, old_value, new_value, "normalize", "normalization_engine")

    def log_enrichment(self, record_idx: int, field: str, old_value, new_value, source: str, confidence: float):
        """Convenience: log an enrichment fill."""
        self.log(record_idx, field, old_value, new_value, "enrich", source, confidence)

    def log_merge(self, record_idx: int, field: str, old_value, new_value, confidence: float = 0.9):
        """Convenience: log a dedup merge."""
        self.log(record_idx, field, old_value, new_value, "dedupe_merge", "dedup_engine", confidence)

    def log_validation(self, record_idx: int, field: str, old_value, new_value, source: str):
        """Convenience: log a validation result."""
        self.log(record_idx, field, old_value, new_value, "validate", source)

    @property
    def summary(self) -> dict:
        """Return summary stats of the audit log."""
        if not self.entries:
            return {"total_changes": 0}

        by_type = {}
        for entry in self.entries:
            t = entry["change_type"]
            by_type[t] = by_type.get(t, 0) + 1

        return {
            "total_changes": len(self.entries),
            "by_type": by_type,
            "unique_records_affected": len(set(e["record_idx"] for e in self.entries)),
            "unique_fields_affected": len(set(e["field"] for e in self.entries)),
        }

    def to_dataframe(self) -> pd.DataFrame:
        """Export as DataFrame."""
        return pd.DataFrame(self.entries)

    def export_json(self, path: str | Path) -> None:
        """Export to JSON file."""
        Path(path).write_text(json.dumps(self.entries, indent=2, default=str), encoding="utf-8")

    def export_csv(self, path: str | Path) -> None:
        """Export to CSV file."""
        self.to_dataframe().to_csv(path, index=False)


# Global audit log instance
_global_log = AuditLog()


def get_audit_log() -> AuditLog:
    """Get the global audit log instance."""
    return _global_log


def reset_audit_log() -> AuditLog:
    """Reset and return a fresh audit log."""
    global _global_log
    _global_log = AuditLog()
    return _global_log
