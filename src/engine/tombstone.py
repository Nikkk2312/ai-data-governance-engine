"""Tombstone/archive records: keep merged and deleted records for the audit trail.

The archive lives in memory for the life of the process.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime

import pandas as pd

from engine.columns import is_filled, text


class TombstoneRecord:
    """A record that has been merged or deleted (kept for audit trail)."""

    def __init__(self, original_data: dict, reason: str, merged_into: str = None,
                 action: str = "merged"):
        # A random id: two records can never share one, whatever their content
        self.id = f"tomb_{uuid.uuid4().hex[:12]}"
        self.original_data = original_data
        self.reason = reason
        self.merged_into = merged_into  # ID or email of surviving record
        self.action = action  # merged, deleted, purged, anonymized
        self.created_at = datetime.now().isoformat()
        self.ttl_days: int | None = None  # how long to keep the tombstone

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "action": self.action,
            "reason": self.reason,
            "merged_into": self.merged_into,
            "created_at": self.created_at,
            "original_fields": [str(k) for k in self.original_data.keys()],
            "original_email": text(self.original_data.get("email")) or "unknown",
        }

    def to_full_dict(self) -> dict:
        """Full dict including original data (for recovery)."""
        d = self.to_dict()
        d["original_data"] = self.original_data
        return d


class TombstoneManager:
    """Manages tombstone records for merged/deleted entries."""

    def __init__(self, max_records: int = 10000):
        self.records: list[TombstoneRecord] = []
        self.max_records = max_records

    def archive(self, data: dict, reason: str, merged_into: str = None,
                action: str = "merged") -> TombstoneRecord:
        """Archive a record as a tombstone."""
        tombstone = TombstoneRecord(data, reason, merged_into, action)
        self.records.append(tombstone)

        # Trim if over capacity
        if len(self.records) > self.max_records:
            self.records = self.records[-self.max_records:]

        return tombstone

    def archive_dataframe_rows(self, df: pd.DataFrame, indices: list,
                               reason: str, action: str = "merged") -> int:
        """Archive multiple rows from a DataFrame.

        ``indices`` are index labels. Every row that carries a listed label is
        archived (a label can sit on more than one row). Returns the number of
        rows archived.
        """
        wanted = list(indices or [])
        rows = df[df.index.isin(wanted)]
        count = 0
        for record in rows.to_dict("records"):
            # Missing values (None, NaN, NaT) are stored as None
            record = {k: (v if is_filled(v) or isinstance(v, str) else None) for k, v in record.items()}
            self.archive(record, reason, action=action)
            count += 1
        return count

    def search(self, email: str = None, query: str = None) -> list[dict]:
        """Search tombstone records."""
        results = []

        for tomb in self.records:
            if email:
                tomb_email = text(tomb.original_data.get("email")).lower()
                if email.lower() in tomb_email:
                    results.append(tomb.to_dict())
            elif query:
                # Search across all fields
                data_str = json.dumps(tomb.original_data, default=str).lower()
                if query.lower() in data_str:
                    results.append(tomb.to_dict())
            else:
                results.append(tomb.to_dict())

        return results[:50]

    def recover(self, tombstone_id: str) -> dict | None:
        """Recover a tombstoned record (return its original data)."""
        for tomb in self.records:
            if tomb.id == tombstone_id:
                return tomb.original_data
        return None

    def purge_expired(self, max_age_days: int = 365) -> int:
        """Remove tombstones older than max_age_days."""
        from datetime import timedelta
        cutoff = datetime.now() - timedelta(days=max_age_days)
        before = len(self.records)
        self.records = [
            r for r in self.records
            if datetime.fromisoformat(r.created_at) > cutoff
        ]
        return before - len(self.records)

    def get_stats(self) -> dict:
        by_action = {}
        by_reason = {}
        for r in self.records:
            by_action[r.action] = by_action.get(r.action, 0) + 1
            by_reason[r.reason] = by_reason.get(r.reason, 0) + 1

        return {
            "total_tombstones": len(self.records),
            "by_action": by_action,
            "by_reason": dict(list(by_reason.items())[:10]),
            "capacity_used": round(len(self.records) / self.max_records, 3),
            "oldest": self.records[0].created_at if self.records else None,
            "newest": self.records[-1].created_at if self.records else None,
        }

    def list_recent(self, limit: int = 20) -> list[dict]:
        return [r.to_dict() for r in self.records[-limit:]]
