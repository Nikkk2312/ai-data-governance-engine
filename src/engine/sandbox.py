"""Sandbox testing — preview operations before committing to production data."""

from __future__ import annotations

import json
from datetime import datetime

import pandas as pd


class Sandbox:
    """Isolated environment for testing operations without affecting live data."""

    def __init__(self, df: pd.DataFrame, name: str = "sandbox"):
        self.name = name
        self.original = df.copy()
        self.current = df.copy()
        self.operations: list[dict] = []
        self.created_at = datetime.now().isoformat()

    def apply_operation(self, operation: str, func, *args, **kwargs) -> dict:
        """Apply an operation in the sandbox and track changes."""
        before_count = len(self.current)
        before_cols = list(self.current.columns)

        try:
            result = func(self.current, *args, **kwargs)
            if isinstance(result, tuple):
                self.current = result[0]
                extra = result[1] if len(result) > 1 else None
            else:
                self.current = result
                extra = None
        except Exception as e:
            return {
                "operation": operation,
                "status": "error",
                "error": str(e),
            }

        after_count = len(self.current)
        after_cols = list(self.current.columns)

        op_record = {
            "operation": operation,
            "status": "success",
            "timestamp": datetime.now().isoformat(),
            "rows_before": before_count,
            "rows_after": after_count,
            "rows_changed": abs(after_count - before_count),
            "columns_added": [c for c in after_cols if c not in before_cols],
            "columns_removed": [c for c in before_cols if c not in after_cols],
        }
        if extra:
            op_record["extra"] = extra

        self.operations.append(op_record)
        return op_record

    def diff(self) -> dict:
        """Get diff between original and current sandbox state."""
        orig = self.original
        curr = self.current

        return {
            "rows_original": len(orig),
            "rows_current": len(curr),
            "rows_added": max(0, len(curr) - len(orig)),
            "rows_removed": max(0, len(orig) - len(curr)),
            "columns_added": [c for c in curr.columns if c not in orig.columns],
            "columns_removed": [c for c in orig.columns if c not in curr.columns],
            "operations_applied": len(self.operations),
            "null_change": {
                "before": int(orig.isna().sum().sum()),
                "after": int(curr.isna().sum().sum()),
            },
        }

    def preview(self, n: int = 10) -> list[dict]:
        """Preview current sandbox state."""
        return json.loads(self.current.head(n).to_json(orient="records", default_handler=str))

    def commit(self) -> pd.DataFrame:
        """Commit sandbox changes — return the modified DataFrame."""
        return self.current.copy()

    def rollback(self):
        """Rollback all sandbox changes."""
        self.current = self.original.copy()
        self.operations = []

    def get_summary(self) -> dict:
        return {
            "name": self.name,
            "created_at": self.created_at,
            "operations_count": len(self.operations),
            "operations": self.operations,
            "diff": self.diff(),
        }


class SandboxManager:
    """Manages multiple sandboxes."""

    def __init__(self):
        self.sandboxes: dict[str, Sandbox] = {}

    def create(self, df: pd.DataFrame, name: str = None) -> str:
        """Create a new sandbox from a DataFrame. Returns sandbox ID."""
        import hashlib
        sandbox_id = hashlib.md5(f"{name}-{datetime.now().isoformat()}".encode()).hexdigest()[:8]
        self.sandboxes[sandbox_id] = Sandbox(df, name or sandbox_id)
        return sandbox_id

    def get(self, sandbox_id: str) -> Sandbox | None:
        return self.sandboxes.get(sandbox_id)

    def delete(self, sandbox_id: str) -> bool:
        if sandbox_id in self.sandboxes:
            del self.sandboxes[sandbox_id]
            return True
        return False

    def list_sandboxes(self) -> list[dict]:
        return [
            {
                "id": sid,
                "name": sb.name,
                "created_at": sb.created_at,
                "operations": len(sb.operations),
                "rows": len(sb.current),
            }
            for sid, sb in self.sandboxes.items()
        ]
