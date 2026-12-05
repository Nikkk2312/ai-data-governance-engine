"""Duplicate review queue: side-by-side comparison for manual merge decisions.

The queue holds the gray-zone pairs the deduplication step would not merge on
its own (75 to 92 percent similar). A person decides each pair: "merged",
"not_duplicate" or "skipped". A "merged" decision really merges the two
records when the data is passed to :meth:`ReviewQueue.apply_decision`.
"""

from __future__ import annotations

import uuid
from datetime import datetime

import pandas as pd

from engine import columns as cols

VALID_DECISIONS = ("merged", "not_duplicate", "skipped")
_DECISION_ALIASES = {"merge": "merged", "skip": "skipped", "not_a_duplicate": "not_duplicate",
                     "different": "not_duplicate", "keep_both": "not_duplicate"}


class ReviewItem:
    """A pair of records requiring human review."""

    def __init__(self, record_a: dict, record_b: dict, similarity: float,
                 match_fields: list[str], reason: str = "fuzzy_match"):
        self.id = f"rev_{uuid.uuid4().hex[:10]}"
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

    def load_pairs(self, pairs: list[dict], keep_decided: bool = True) -> int:
        """Replace the pending items with the gray-zone pairs a deduplication run reported."""
        decided = [i for i in self.items if i.status != "pending"] if keep_decided else []
        already_ruled = {self._pair_key(i.record_a, i.record_b) for i in decided if i.status == "not_duplicate"}
        self.items = decided
        for pair in pairs:
            a, b = pair.get("record_a", {}), pair.get("record_b", {})
            if self._pair_key(a, b) in already_ruled:
                continue  # someone already said these two are different people
            self.add_pair(a, b, float(pair.get("similarity", 0)), self._get_match_fields(a, b),
                          pair.get("reason") or "fuzzy_match")
        return len(self.get_pending(limit=len(self.items) or 1))

    def generate_from_dataframe(self, df: pd.DataFrame, threshold_low: float = 75,
                                threshold_high: float = 92, max_pairs: int = 50) -> int:
        """Find potential duplicates in the gray zone and add to queue.

        Uses the same comparison as the deduplication step, so the queue shows
        exactly the pairs that step holds back.
        """
        from engine.dedupe import deduplicate

        config = {"deduplication": {"fuzzy": {
            "enabled": True, "auto_merge_threshold": threshold_high, "review_threshold": threshold_low}}}
        _, stats = deduplicate(df, config)
        pairs = sorted(stats.get("review_queue", []), key=lambda p: -p.get("similarity", 0))[:max_pairs]
        self.load_pairs(pairs)
        return len(self.items)

    def get_item(self, item_id: str) -> ReviewItem | None:
        for item in self.items:
            if item.id == item_id:
                return item
        return None

    def decide(self, item_id: str, decision: str, decided_by: str = "user") -> bool:
        """Record a decision on a review item. Returns False for an unknown id or decision."""
        decision = _DECISION_ALIASES.get(str(decision).strip().lower(), str(decision).strip().lower())
        item = self.get_item(item_id)
        if item is None or decision not in VALID_DECISIONS:
            return False
        item.status = decision
        item.decision = decision
        item.decided_by = decided_by
        item.decided_at = datetime.now().isoformat()
        return True

    def apply_decision(self, df: pd.DataFrame, item_id: str, decision: str,
                       decided_by: str = "user") -> tuple[pd.DataFrame, dict]:
        """Record a decision and, for "merged", merge the two records in ``df``.

        Returns the (possibly changed) data and a short result. Nothing is
        merged when either record can no longer be found in the data.
        """
        item = self.get_item(item_id)
        if item is None:
            return df, {"decided": False, "merged": False, "error": "Unknown review item id"}
        if not self.decide(item_id, decision, decided_by):
            return df, {"decided": False, "merged": False,
                        "error": f"Decision must be one of: {', '.join(VALID_DECISIONS)}"}
        if item.status != "merged":
            return df, {"decided": True, "merged": False, "decision": item.status}

        from engine.dedupe import merge_duplicates

        idx_a, idx_b = self._locate(df, item.record_a), self._locate(df, item.record_b)
        if idx_a is None or idx_b is None or idx_a == idx_b:
            item.status = "skipped"
            item.decision = "skipped"
            return df, {"decided": True, "merged": False, "decision": "skipped",
                        "error": "One of the two records is no longer in the data, so nothing was merged"}
        email_col = cols.primary_email_column(df, prefer_normalized=False)
        merged = merge_duplicates(df, [{idx_a, idx_b}], email_col=email_col)
        return merged, {"decided": True, "merged": True, "decision": "merged",
                        "records_before": len(df), "records_after": len(merged)}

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

    @staticmethod
    def _pair_key(a: dict, b: dict) -> frozenset:
        def key(record: dict) -> tuple:
            return tuple(sorted((str(k), cols.text(v).lower()) for k, v in record.items()))
        return frozenset((key(a), key(b)))

    @staticmethod
    def _locate(df: pd.DataFrame, record: dict):
        """Index of the row whose values match the stored record, or None."""
        fields = [f for f in record if f in df.columns]
        if not fields:
            return None
        mask = pd.Series(True, index=df.index)
        for field in fields:
            mask &= df[field].map(lambda v: cols.text(v)) == cols.text(record[field])
        hits = df.index[mask]
        return hits[0] if len(hits) else None

    def _get_match_fields(self, a: dict, b: dict) -> list[str]:
        """Identify which fields match between two records."""
        matching = []
        for key in a:
            if key in b:
                val_a = cols.text(a[key]).lower()
                val_b = cols.text(b[key]).lower()
                if val_a and val_b and val_a == val_b:
                    matching.append(key)
        return matching
