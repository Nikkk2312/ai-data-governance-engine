"""Data retention policy engine — configure TTLs, auto-purge stale records, compliance."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import pandas as pd


class RetentionPolicy:
    """Defines a data retention rule."""

    def __init__(self, name: str, field: str, max_age_days: int,
                 action: str = "flag", condition: dict = None):
        self.name = name
        self.field = field  # date field to check age against
        self.max_age_days = max_age_days
        self.action = action  # flag, delete, anonymize
        self.condition = condition  # optional filter condition
        self.created_at = datetime.now().isoformat()

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "field": self.field,
            "max_age_days": self.max_age_days,
            "action": self.action,
            "condition": self.condition,
            "created_at": self.created_at,
        }


class RetentionManager:
    """Manages multiple retention policies and enforces them."""

    def __init__(self):
        self.policies: list[RetentionPolicy] = []

    def add_policy(self, name: str, field: str, max_age_days: int,
                   action: str = "flag", condition: dict = None) -> RetentionPolicy:
        policy = RetentionPolicy(name, field, max_age_days, action, condition)
        self.policies.append(policy)
        return policy

    def remove_policy(self, name: str) -> bool:
        before = len(self.policies)
        self.policies = [p for p in self.policies if p.name != name]
        return len(self.policies) < before

    def evaluate(self, df: pd.DataFrame) -> dict:
        """Evaluate all policies against a DataFrame. Returns report."""
        results = []
        total_affected = 0
        now = datetime.now()

        for policy in self.policies:
            if policy.field not in df.columns:
                results.append({
                    "policy": policy.name,
                    "status": "skipped",
                    "reason": f"Field '{policy.field}' not found",
                })
                continue

            # Parse dates
            dates = pd.to_datetime(df[policy.field], errors="coerce")
            cutoff = now - timedelta(days=policy.max_age_days)
            expired_mask = dates < cutoff
            expired_mask = expired_mask.fillna(False)

            # Apply condition filter if present
            if policy.condition:
                for col, val in policy.condition.items():
                    if col in df.columns:
                        expired_mask &= df[col].astype(str) == str(val)

            affected = int(expired_mask.sum())
            total_affected += affected

            results.append({
                "policy": policy.name,
                "field": policy.field,
                "max_age_days": policy.max_age_days,
                "action": policy.action,
                "records_affected": affected,
                "cutoff_date": cutoff.isoformat(),
                "percentage": round(affected / len(df) * 100, 1) if len(df) > 0 else 0,
            })

        return {
            "policies_evaluated": len(results),
            "total_records_affected": total_affected,
            "results": results,
        }

    def enforce(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        """Enforce retention policies — apply actions (flag/delete/anonymize)."""
        now = datetime.now()
        actions_taken = []
        df = df.copy()

        if "retention_status" not in df.columns:
            df["retention_status"] = "active"

        for policy in self.policies:
            if policy.field not in df.columns:
                continue

            dates = pd.to_datetime(df[policy.field], errors="coerce")
            cutoff = now - timedelta(days=policy.max_age_days)
            expired_mask = dates < cutoff
            expired_mask = expired_mask.fillna(False)

            if policy.condition:
                for col, val in policy.condition.items():
                    if col in df.columns:
                        expired_mask &= df[col].astype(str) == str(val)

            affected = int(expired_mask.sum())
            if affected == 0:
                continue

            if policy.action == "flag":
                df.loc[expired_mask, "retention_status"] = "expired"
            elif policy.action == "delete":
                df = df[~expired_mask]
            elif policy.action == "anonymize":
                # Anonymize PII fields
                pii_fields = [c for c in df.columns if any(
                    k in c.lower() for k in ["email", "phone", "name", "address"]
                )]
                for field in pii_fields:
                    df.loc[expired_mask, field] = "[REDACTED]"
                df.loc[expired_mask, "retention_status"] = "anonymized"

            actions_taken.append({
                "policy": policy.name,
                "action": policy.action,
                "records_affected": affected,
            })

        summary = {
            "actions_taken": len(actions_taken),
            "details": actions_taken,
            "records_remaining": len(df),
        }
        return df, summary

    def list_policies(self) -> list[dict]:
        return [p.to_dict() for p in self.policies]

    def get_default_policies(self) -> list[RetentionPolicy]:
        """Generate sensible default retention policies."""
        defaults = [
            ("stale_records_90d", "last_updated", 90, "flag"),
            ("old_records_365d", "created_at", 365, "flag"),
            ("bounced_30d", "bounce_date", 30, "delete"),
        ]
        for name, field, days, action in defaults:
            self.add_policy(name, field, days, action)
        return self.policies
