"""Dedup statistics — track merge counts, match rates, quality over time."""

from __future__ import annotations

from datetime import datetime

import pandas as pd


class DedupStats:
    """Tracks deduplication statistics over time."""

    def __init__(self):
        self.runs: list[dict] = []
        self.total_merged = 0
        self.total_scanned = 0

    def record_run(self, before_count: int, after_count: int,
                   duplicates_found: int, method: str = "fuzzy",
                   details: dict = None):
        """Record a dedup run."""
        merged = before_count - after_count
        self.total_merged += merged
        self.total_scanned += before_count

        run = {
            "timestamp": datetime.now().isoformat(),
            "before_count": before_count,
            "after_count": after_count,
            "duplicates_found": duplicates_found,
            "records_merged": merged,
            "merge_rate": round(merged / before_count, 4) if before_count > 0 else 0,
            "method": method,
            "details": details or {},
        }
        self.runs.append(run)
        return run

    def get_summary(self) -> dict:
        """Get overall dedup statistics."""
        if not self.runs:
            return {
                "total_runs": 0,
                "total_merged": 0,
                "total_scanned": 0,
                "avg_merge_rate": 0,
            }

        return {
            "total_runs": len(self.runs),
            "total_merged": self.total_merged,
            "total_scanned": self.total_scanned,
            "avg_merge_rate": round(sum(r["merge_rate"] for r in self.runs) / len(self.runs), 4),
            "last_run": self.runs[-1] if self.runs else None,
            "trend": self._compute_trend(),
        }

    def _compute_trend(self) -> str:
        """Compute if dedup quality is improving or declining."""
        if len(self.runs) < 2:
            return "insufficient_data"
        recent = self.runs[-3:]
        rates = [r["merge_rate"] for r in recent]
        if rates[-1] < rates[0]:
            return "improving"  # fewer dupes found = cleaner data
        elif rates[-1] > rates[0]:
            return "declining"
        return "stable"

    def analyze_duplicates(self, df: pd.DataFrame) -> dict:
        """Analyze current duplicate state of a DataFrame."""
        total = len(df)
        exact_dupes = int(df.duplicated().sum())
        exact_rate = round(exact_dupes / total, 4) if total > 0 else 0

        # Check by key fields
        field_dupes = {}
        for col in df.columns:
            if any(k in col.lower() for k in ["email", "phone", "linkedin"]):
                non_null = df[col].dropna()
                if len(non_null) > 0:
                    dupes = int(non_null.duplicated().sum())
                    if dupes > 0:
                        field_dupes[col] = {
                            "duplicates": dupes,
                            "rate": round(dupes / len(non_null), 4),
                        }

        # Domain-level clustering
        domain_col = None
        for col in df.columns:
            if "domain" in col.lower() and "canonical" in col.lower():
                domain_col = col
                break

        domain_clusters = {}
        if domain_col:
            domain_counts = df[domain_col].dropna().value_counts()
            multi = domain_counts[domain_counts > 1]
            domain_clusters = {
                "domains_with_multiple_records": int(len(multi)),
                "max_records_per_domain": int(multi.max()) if len(multi) > 0 else 0,
                "top_domains": multi.head(5).to_dict(),
            }

        return {
            "total_records": total,
            "exact_duplicates": exact_dupes,
            "exact_duplicate_rate": exact_rate,
            "field_duplicates": field_dupes,
            "domain_clusters": domain_clusters,
            "estimated_unique_records": total - exact_dupes,
            "data_quality_impact": "high" if exact_rate > 0.1 else "medium" if exact_rate > 0.03 else "low",
        }

    def get_history(self) -> list[dict]:
        return self.runs
