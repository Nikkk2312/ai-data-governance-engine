"""Duplicate review queue — side-by-side comparison for manual merge decisions."""

from __future__ import annotations

import json
from datetime import datetime

import pandas as pd
from rapidfuzz import fuzz


class ReviewItem:
    """A pair of records requiring human review."""

    def __init__(self, record_a: dict, record_b: dict, similarity: float,
                 match_fields: list[str], reason: str = "fuzzy_match"):
        self.id = f"rev_{hash(json.dumps(record_a, default=str)[:50]) % 10000:04d}"
        self.record_a = record_a
        self.record_b = record_b
        self.similarity = similarity
        self.match_fields = match_fields
        self.reason = reason
        self.status = "pending"  # pending, merged, skipped, not_duplicate
        self.decision: str | None = None
        self.decided_by: str | None = None
        self.created_at = datetime.now().isoformat()
        self.decided_at: str | None = None

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "record_a": self.record_a,
            "record_b": self.record_b,
            "similarity": self.similarity,
            "match_fields": self.match_fields,
            "reason": self.reason,
            "status": self.status,
            "decision": self.decision,
            "decided_by": self.decided_by,
            "created_at": self.created_at,
            "decided_at": self.decided_at,
        }


class ReviewQueue:
    """Manages a queue of duplicate pairs for human review."""

    def __init__(self):
        self.items: list[ReviewItem] = []

    def add_pair(self, record_a: dict, record_b: dict, similarity: float,
                 match_fields: list[str], reason: str = "fuzzy_match") -> ReviewItem:
        item = ReviewItem(record_a, record_b, similarity, match_fields, reason)
        self.items.append(item)
        return item

    def generate_from_dataframe(self, df: pd.DataFrame, threshold_low: float = 70,
                                threshold_high: float = 92, max_pairs: int = 50) -> int:
        """Find potential duplicates in the gray zone and add to queue."""
        self.items = []  # Reset queue

        # Identify key fields for comparison
        email_col = self._find_col(df, "email")
        name_col = self._find_col(df, "name") or self._find_col(df, "first_name")
        company_col = self._find_col(df, "company")
        domain_col = self._find_col(df, "domain")

        # Group by domain for efficient comparison
        if domain_col:
            groups = df.groupby(domain_col)
            pairs_found = 0

            for domain, group in groups:
                if len(group) < 2 or pairs_found >= max_pairs:
                    break

                records = group.to_dict("records")
                for i in range(len(records)):
                    if pairs_found >= max_pairs:
                        break
                    for j in range(i + 1, len(records)):
                        sim = self._compute_similarity(records[i], records[j], name_col, company_col)
                        if threshold_low <= sim < threshold_high:
                            match_fields = self._get_match_fields(records[i], records[j])
                            self.add_pair(records[i], records[j], sim, match_fields)
                            pairs_found += 1

        return len(self.items)

    def decide(self, item_id: str, decision: str, decided_by: str = "user") -> bool:
        """Make a decision on a review item."""
        for item in self.items:
            if item.id == item_id:
                item.status = decision  # merged, skipped, not_duplicate
                item.decision = decision
                item.decided_by = decided_by
                item.decided_at = datetime.now().isoformat()
                return True
        return False

    def get_pending(self, limit: int = 10) -> list[dict]:
        """Get pending review items."""
        pending = [i for i in self.items if i.status == "pending"]
        return [i.to_dict() for i in pending[:limit]]

    def get_stats(self) -> dict:
        by_status = {}
        for item in self.items:
            by_status[item.status] = by_status.get(item.status, 0) + 1

        return {
            "total_items": len(self.items),
            "by_status": by_status,
            "avg_similarity": round(
                sum(i.similarity for i in self.items) / len(self.items), 1
            ) if self.items else 0,
            "pending_count": by_status.get("pending", 0),
        }

    def _compute_similarity(self, a: dict, b: dict, name_col: str | None,
                            company_col: str | None) -> float:
        """Compute overall similarity between two records."""
        scores = []

        if name_col:
            name_a = str(a.get(name_col, ""))
            name_b = str(b.get(name_col, ""))
            if name_a and name_b:
                scores.append(fuzz.token_sort_ratio(name_a, name_b))

        if company_col:
            comp_a = str(a.get(company_col, ""))
            comp_b = str(b.get(company_col, ""))
            if comp_a and comp_b:
                scores.append(fuzz.token_sort_ratio(comp_a, comp_b))

        return sum(scores) / len(scores) if scores else 0

    def _get_match_fields(self, a: dict, b: dict) -> list[str]:
        """Identify which fields match between two records."""
        matching = []
        for key in a:
            if key in b:
                val_a = str(a[key]).strip().lower()
                val_b = str(b[key]).strip().lower()
                if val_a and val_b and val_a == val_b:
                    matching.append(key)
        return matching

    def _find_col(self, df: pd.DataFrame, keyword: str) -> str | None:
        for col in df.columns:
            if keyword in col.lower():
                return col
        return None
