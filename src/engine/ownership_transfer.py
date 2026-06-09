"""Mass ownership transfer — reassign records after merge/dedup/territory changes."""

from __future__ import annotations

from datetime import datetime
from collections import defaultdict

import pandas as pd


class OwnershipManager:
    """Manages record ownership and mass transfers."""

    def __init__(self):
        self.transfers: list[dict] = []
        self.current_owners: dict[str, str] = {}  # record_id -> owner_id
        self.owner_counts: dict[str, int] = defaultdict(int)

    def assign_owner(self, record_id: str, owner_id: str, reason: str = "manual") -> dict:
        """Assign or reassign ownership of a record."""
        previous = self.current_owners.get(record_id)
        self.current_owners[record_id] = owner_id

        if previous:
            self.owner_counts[previous] = max(0, self.owner_counts[previous] - 1)
        self.owner_counts[owner_id] += 1

        transfer = {
            "record_id": record_id,
            "from_owner": previous,
            "to_owner": owner_id,
            "reason": reason,
            "timestamp": datetime.now().isoformat(),
        }
        self.transfers.append(transfer)
        return transfer

    def bulk_transfer(self, from_owner: str, to_owner: str,
                      reason: str = "territory_change") -> dict:
        """Transfer all records from one owner to another."""
        transferred = 0
        for record_id, owner in list(self.current_owners.items()):
            if owner == from_owner:
                self.current_owners[record_id] = to_owner
                transferred += 1
                self.transfers.append({
                    "record_id": record_id,
                    "from_owner": from_owner,
                    "to_owner": to_owner,
                    "reason": reason,
                    "timestamp": datetime.now().isoformat(),
                })

        self.owner_counts[to_owner] = self.owner_counts.get(to_owner, 0) + transferred
        self.owner_counts[from_owner] = 0

        return {"transferred": transferred, "from": from_owner, "to": to_owner}

    def transfer_by_criteria(self, df: pd.DataFrame, criteria: dict,
                             to_owner: str, owner_col: str = "owner") -> tuple[pd.DataFrame, dict]:
        """Transfer records matching criteria to a new owner."""
        df = df.copy()
        mask = pd.Series([True] * len(df), index=df.index)

        for field, value in criteria.items():
            if field in df.columns:
                mask &= df[field].astype(str).str.lower() == str(value).lower()

        before_count = mask.sum()
        if owner_col in df.columns:
            df.loc[mask, owner_col] = to_owner
        else:
            df[owner_col] = ""
            df.loc[mask, owner_col] = to_owner

        return df, {
            "transferred": int(before_count),
            "to_owner": to_owner,
            "criteria": criteria,
        }

    def round_robin_assign(self, df: pd.DataFrame, owners: list[str],
                           owner_col: str = "owner") -> tuple[pd.DataFrame, dict]:
        """Assign records to owners in round-robin fashion."""
        df = df.copy()
        assignments = []
        for i, idx in enumerate(df.index):
            owner = owners[i % len(owners)]
            assignments.append(owner)
        df[owner_col] = assignments

        dist = pd.Series(assignments).value_counts().to_dict()
        return df, {"assigned": len(df), "distribution": dist}

    def get_owner_workload(self) -> dict:
        """Get current workload per owner."""
        return dict(self.owner_counts)

    def get_transfer_history(self, limit: int = 50) -> list[dict]:
        return self.transfers[-limit:]

    def get_stats(self) -> dict:
        return {
            "total_records_tracked": len(self.current_owners),
            "total_transfers": len(self.transfers),
            "active_owners": len([c for c in self.owner_counts.values() if c > 0]),
            "workload": dict(self.owner_counts),
        }
