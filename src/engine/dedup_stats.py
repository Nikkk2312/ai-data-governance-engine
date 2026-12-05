"""Dedup statistics: a log of dedup runs and counts of the duplicates in a table.

``record_run`` stores the numbers a caller reports. ``analyze_duplicates``
counts repeated rows and repeated values in the contact columns (email,
phone, LinkedIn) of the data it is given. Blank cells are never counted as
duplicates of each other.
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd

from engine import columns as cols


def _key_columns(df: pd.DataFrame) -> list:
    """Columns that identify a contact: raw emails, raw phones and LinkedIn links.

    The cleaned copies the engine writes next to them ("email_normalized",
    "phone_e164") are included. Columns about an email or a phone
    ("email_category", "phone_valid") hold labels that repeat by design,
    so they are left out.
    """
    wanted = set(cols.email_columns(df)) | set(cols.phone_columns(df))
    for col in df.columns:
        if "linkedin" in str(col).lower() and not cols.is_derived(col):
            wanted.add(col)
    for col in list(wanted):
        for suffix in ("_normalized", "_e164"):
            if f"{col}{suffix}" in df.columns:
                wanted.add(f"{col}{suffix}")
    return [col for col in df.columns if col in wanted]


def _filled_keys(series: pd.Series) -> list[str]:
    """The filled cells of a column as lower-case text, so "A@x" and "a@x " count as one value."""
    return [cols.text(value).lower() for value in series if cols.is_filled(value)]


def _exact_duplicates(df: pd.DataFrame) -> int:
    try:
        return int(df.duplicated().sum())
    except TypeError:  # cells that cannot be hashed, such as lists
        return int(df.astype(str).duplicated().sum())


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
        """Compare the merge rate of the newest run with the run up to two before it.

        A falling merge rate is reported as "improving" (fewer duplicates
        were found), a rising one as "declining".
        """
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
        exact_dupes = _exact_duplicates(df)
        exact_rate = round(exact_dupes / total, 4) if total > 0 else 0

        # Check by key fields
        field_dupes = {}
        key_columns = _key_columns(df)
        for col in key_columns:
            series = df[col]
            if isinstance(series, pd.DataFrame):  # repeated column name: take the first
                series = series.iloc[:, 0]
            keys = _filled_keys(series)
            if keys:
                dupes = len(keys) - len(set(keys))
                if dupes > 0:
                    field_dupes[str(col)] = {
                        "duplicates": dupes,
                        "rate": round(dupes / len(keys), 4),
                    }

        # Domain-level clustering
        domain_col = None
        for col in df.columns:
            if "domain" in str(col).lower() and "canonical" in str(col).lower():
                domain_col = col
                break

        domain_clusters = {}
        if domain_col is not None:
            series = df[domain_col]
            if isinstance(series, pd.DataFrame):
                series = series.iloc[:, 0]
            domain_counts = pd.Series(_filled_keys(series), dtype=object).value_counts()
            multi = domain_counts[domain_counts > 1]
            domain_clusters = {
                "domains_with_multiple_records": int(len(multi)),
                "max_records_per_domain": int(multi.max()) if len(multi) > 0 else 0,
                "top_domains": {str(domain): int(count) for domain, count in multi.head(5).items()},
            }

        return {
            "total_records": total,
            "exact_duplicates": exact_dupes,
            "exact_duplicate_rate": exact_rate,
            "field_duplicates": field_dupes,
            "key_columns_checked": [str(col) for col in key_columns],
            "domain_clusters": domain_clusters,
            "estimated_unique_records": total - exact_dupes,
            "data_quality_impact": "high" if exact_rate > 0.1 else "medium" if exact_rate > 0.03 else "low",
        }

    def get_history(self) -> list[dict]:
        return self.runs
