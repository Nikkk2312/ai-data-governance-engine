"""Mass ownership transfer: reassign records after merge, dedup or territory changes."""

from __future__ import annotations

from datetime import datetime
from collections import defaultdict

import pandas as pd

from engine.columns import is_filled, text


def _key(value) -> str:
    """A cell as lower-case text for comparing. 5 and 5.0 give the same key; empty gives ""."""
    key = text(value).lower()
    if key.endswith(".0") and key[:-2].lstrip("-").isdigit():
        key = key[:-2]
    return key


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
        if from_owner == to_owner:
            return {"transferred": 0, "from": from_owner, "to": to_owner}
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
        """Transfer records matching criteria to a new owner.

        Every criterion must hold (text is compared without case). Empty
        criteria, or a criterion on a column the data does not have, match no
        record: nothing is transferred and the report carries an ``error``.
        """
        df = df.copy()
        report = {"transferred": 0, "to_owner": to_owner, "criteria": criteria}

        if not isinstance(criteria, dict) or not criteria:
            report["error"] = "No criteria given. Nothing was transferred."
            return df, report
        missing = [str(field) for field in criteria if field not in df.columns]
        if missing:
            report["error"] = f"Criteria column(s) not found: {', '.join(missing)}. Nothing was transferred."
            return df, report

        mask = pd.Series(True, index=df.index)
        for field, value in criteria.items():
            wanted = [_key(v) for v in value] if isinstance(value, (list, tuple, set)) else [_key(value)]
            wanted = [w for w in wanted if w]
            cells = df[field].map(_key)
            # an empty cell never matches, and an empty criterion value matches nothing
            mask &= cells.isin(wanted).to_numpy()

        matched = mask.to_numpy()
        if owner_col not in df.columns:
            df[owner_col] = pd.Series([""] * len(df), index=df.index, dtype=object)
        elif matched.any() and not pd.api.types.is_string_dtype(df[owner_col].dtype):
            df[owner_col] = df[owner_col].astype(object)
        if matched.any():
            df.loc[matched, owner_col] = to_owner

        report["transferred"] = int(matched.sum())
        return df, report

    def round_robin_assign(self, df: pd.DataFrame, owners: list[str],
                           owner_col: str = "owner") -> tuple[pd.DataFrame, dict]:
        """Assign records to owners in round-robin fashion."""
        df = df.copy()
        owners = [o for o in (owners or []) if is_filled(o)] if not isinstance(owners, str) else [owners]
        if not owners:
            return df, {"assigned": 0, "distribution": {}, "error": "No owners given. Nothing was assigned."}

        assignments = [owners[i % len(owners)] for i in range(len(df))]
        df[owner_col] = pd.Series(assignments, index=df.index, dtype=object)

        dist = pd.Series(assignments, dtype=object).value_counts().to_dict()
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
