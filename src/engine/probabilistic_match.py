"""Probabilistic identity matching — beyond exact + fuzzy, using weighted multi-field scoring."""

from __future__ import annotations

from datetime import datetime

import pandas as pd
from rapidfuzz import fuzz


class MatchConfig:
    """Configuration for probabilistic matching."""

    def __init__(self):
        self.field_weights: dict[str, float] = {
            "email": 0.95,
            "phone": 0.85,
            "linkedin": 0.90,
            "full_name": 0.60,
            "first_name": 0.30,
            "last_name": 0.40,
            "company": 0.50,
            "domain": 0.70,
            "title": 0.20,
        }
        self.match_threshold: float = 0.75
        self.definite_match_threshold: float = 0.95
        self.maybe_match_threshold: float = 0.50


class ProbabilisticMatcher:
    """Multi-field probabilistic identity matching with confidence scoring."""

    def __init__(self, config: MatchConfig = None):
        self.config = config or MatchConfig()
        self.match_log: list[dict] = []

    def find_matches(self, record: dict, candidates_df: pd.DataFrame,
                     top_n: int = 5) -> list[dict]:
        """Find probabilistic matches for a record against a candidate pool."""
        scores = []

        for idx, candidate in candidates_df.iterrows():
            score, breakdown = self._compute_match_score(record, candidate.to_dict())
            if score >= self.config.maybe_match_threshold:
                scores.append({
                    "index": int(idx),
                    "score": round(score, 4),
                    "classification": self._classify_score(score),
                    "breakdown": breakdown,
                })

        # Sort by score descending
        scores.sort(key=lambda x: -x["score"])
        return scores[:top_n]

    def find_all_matches(self, df: pd.DataFrame, threshold: float = None) -> list[dict]:
        """Find all matching pairs within a DataFrame using probabilistic scoring."""
        threshold = threshold or self.config.match_threshold
        matches = []
        n = len(df)

        # Pairwise comparison (with blocking on first letter of email/name for performance)
        blocks = self._create_blocks(df)

        for block_records in blocks.values():
            for i in range(len(block_records)):
                for j in range(i + 1, len(block_records)):
                    idx_a, rec_a = block_records[i]
                    idx_b, rec_b = block_records[j]

                    score, breakdown = self._compute_match_score(rec_a, rec_b)
                    if score >= threshold:
                        matches.append({
                            "record_a": int(idx_a),
                            "record_b": int(idx_b),
                            "score": round(score, 4),
                            "classification": self._classify_score(score),
                            "breakdown": breakdown,
                        })

        matches.sort(key=lambda x: -x["score"])
        self.match_log.append({
            "timestamp": datetime.now().isoformat(),
            "records_compared": n,
            "matches_found": len(matches),
            "threshold": threshold,
        })

        return matches

    def _compute_match_score(self, record_a: dict, record_b: dict) -> tuple[float, dict]:
        """Compute weighted probabilistic match score between two records."""
        total_weight = 0
        weighted_score = 0
        breakdown = {}

        for field_key, weight in self.config.field_weights.items():
            val_a = self._get_field_value(record_a, field_key)
            val_b = self._get_field_value(record_b, field_key)

            if not val_a or not val_b:
                continue

            field_score = self._field_similarity(val_a, val_b, field_key)
            weighted_score += field_score * weight
            total_weight += weight

            if field_score > 0:
                breakdown[field_key] = {
                    "score": round(field_score, 3),
                    "weight": weight,
                    "contribution": round(field_score * weight, 3),
                }

        final_score = weighted_score / total_weight if total_weight > 0 else 0
        return final_score, breakdown

    def _field_similarity(self, val_a: str, val_b: str, field_key: str) -> float:
        """Compute similarity for a specific field type."""
        if field_key in ("email", "phone", "linkedin", "domain"):
            # These should be near-exact
            if val_a.lower().strip() == val_b.lower().strip():
                return 1.0
            # Partial match for email (same domain)
            if field_key == "email" and "@" in val_a and "@" in val_b:
                if val_a.split("@")[-1] == val_b.split("@")[-1]:
                    return 0.3
            return 0.0
        else:
            # Fuzzy match for names, companies, titles
            score = fuzz.ratio(val_a.lower().strip(), val_b.lower().strip())
            return score / 100.0

    def _get_field_value(self, record: dict, field_key: str) -> str | None:
        """Get field value from record, trying various column name patterns."""
        # Direct match
        if field_key in record:
            val = record[field_key]
            return str(val).strip() if pd.notna(val) and str(val).strip() else None

        # Pattern match
        for key, val in record.items():
            if field_key in str(key).lower():
                if pd.notna(val) and str(val).strip():
                    return str(val).strip()
        return None

    def _classify_score(self, score: float) -> str:
        if score >= self.config.definite_match_threshold:
            return "definite_match"
        elif score >= self.config.match_threshold:
            return "probable_match"
        elif score >= self.config.maybe_match_threshold:
            return "possible_match"
        return "no_match"

    def _create_blocks(self, df: pd.DataFrame) -> dict[str, list]:
        """Create blocking groups to reduce pairwise comparisons."""
        blocks = {}

        email_col = None
        for col in df.columns:
            if "email" in col.lower():
                email_col = col
                break

        for idx, row in df.iterrows():
            block_keys = set()

            # Block by email domain
            if email_col:
                email = str(row.get(email_col, ""))
                if "@" in email:
                    domain = email.split("@")[-1].lower()
                    block_keys.add(f"domain:{domain}")

            # Block by first letter of last name
            for col in df.columns:
                if "last" in col.lower() and "name" in col.lower():
                    name = str(row.get(col, "")).strip()
                    if name:
                        block_keys.add(f"name:{name[0].lower()}")

            if not block_keys:
                block_keys.add("_default")

            record = row.to_dict()
            for key in block_keys:
                if key not in blocks:
                    blocks[key] = []
                blocks[key].append((idx, record))

        return blocks

    def get_stats(self) -> dict:
        return {
            "total_match_runs": len(self.match_log),
            "config": {
                "match_threshold": self.config.match_threshold,
                "field_weights": self.config.field_weights,
            },
            "recent_runs": self.match_log[-5:],
        }
