"""Weighted multi-field identity matching.

Each field two records share is compared (exact for email, phone, LinkedIn and
domain; fuzzy for names, company and title) and the results are averaged by
field weight. The score is a weighted similarity between 0 and 1. It is not a
statistical probability.

One kind of shared evidence is thin: a phone line alone, a name alone, a company
alone. Unless an email address or a LinkedIn URL agrees, which belong to one
person, such a comparison is capped below the match threshold and reported as a
possible match.
"""

from __future__ import annotations

import re
from datetime import datetime

import pandas as pd
from rapidfuzz import fuzz

from engine.columns import email_columns, is_derived, is_filled, phone_columns, text

# Fields that identify one person on their own
UNIQUE_FIELDS = ("email", "linkedin")
# The kind of evidence each field gives. First, last and full name are one kind.
FIELD_KINDS = {
    "full_name": "name", "first_name": "name", "last_name": "name",
    "company": "organisation", "domain": "organisation",
}
# Ceiling for a score that rests on one kind of evidence that is not unique to a person
SINGLE_FIELD_CAP = 0.7


def _index_label(idx):
    """An index label as a plain value: a whole number stays a number, anything else becomes text."""
    try:
        if isinstance(idx, bool):
            return str(idx)
        if float(idx) == int(idx):
            return int(idx)
    except (TypeError, ValueError, OverflowError):
        pass
    return str(idx)


def _cell(value) -> str | None:
    """A cell as text, or None when it is missing. A whole float reads without ".0"."""
    if not is_filled(value):
        return None
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return text(value) or None


def _digits(value: str) -> str:
    return re.sub(r"\D", "", value)


class MatchConfig:
    """Configuration for weighted matching."""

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
    """Multi-field identity matching with a weighted similarity score."""

    def __init__(self, config: MatchConfig = None):
        self.config = config or MatchConfig()
        self.match_log: list[dict] = []

    def find_matches(self, record: dict, candidates_df: pd.DataFrame,
                     top_n: int = 5) -> list[dict]:
        """Find likely matches for a record against a candidate pool."""
        scores = []

        for label, candidate in zip(candidates_df.index, candidates_df.to_dict("records")):
            score, breakdown = self._compute_match_score(record, candidate)
            if score >= self.config.maybe_match_threshold:
                scores.append({
                    "index": _index_label(label),
                    "score": round(score, 4),
                    "classification": self._classify_score(score),
                    "breakdown": breakdown,
                    "fields_compared": len(breakdown),
                })

        # Sort by score descending
        scores.sort(key=lambda x: -x["score"])
        return scores[:top_n]

    def find_all_matches(self, df: pd.DataFrame, threshold: float = None) -> list[dict]:
        """Find all matching pairs within a DataFrame. Each pair is reported once."""
        threshold = threshold or self.config.match_threshold
        matches = []
        n = len(df)

        # Pairwise comparison inside blocks (same email domain, last-name initial or phone)
        blocks = self._create_blocks(df)
        seen: set[tuple[int, int]] = set()

        for block_records in blocks.values():
            for i in range(len(block_records)):
                for j in range(i + 1, len(block_records)):
                    pos_a, label_a, rec_a = block_records[i]
                    pos_b, label_b, rec_b = block_records[j]

                    # Two records can share more than one block
                    if (pos_a, pos_b) in seen:
                        continue
                    seen.add((pos_a, pos_b))

                    score, breakdown = self._compute_match_score(rec_a, rec_b)
                    if score >= threshold:
                        matches.append({
                            "record_a": _index_label(label_a),
                            "record_b": _index_label(label_b),
                            "score": round(score, 4),
                            "classification": self._classify_score(score),
                            "breakdown": breakdown,
                            "fields_compared": len(breakdown),
                        })

        matches.sort(key=lambda x: -x["score"])
        self.match_log.append({
            "timestamp": datetime.now().isoformat(),
            "records_compared": n,
            "pairs_compared": len(seen),
            "matches_found": len(matches),
            "threshold": threshold,
        })

        return matches

    def _compute_match_score(self, record_a: dict, record_b: dict) -> tuple[float, dict]:
        """Weighted similarity of two records over the fields both of them hold."""
        total_weight = 0
        weighted_score = 0
        breakdown = {}
        kinds_compared = set()
        unique_field_agrees = False

        for field_key, weight in self.config.field_weights.items():
            val_a = self._get_field_value(record_a, field_key)
            val_b = self._get_field_value(record_b, field_key)

            if not val_a or not val_b:
                continue

            field_score = self._field_similarity(val_a, val_b, field_key)
            weighted_score += field_score * weight
            total_weight += weight
            kinds_compared.add(FIELD_KINDS.get(field_key, field_key))
            if field_key in UNIQUE_FIELDS and field_score >= 1.0:
                unique_field_agrees = True

            if field_score > 0:
                breakdown[field_key] = {
                    "score": round(field_score, 3),
                    "weight": weight,
                    "contribution": round(field_score * weight, 3),
                }

        final_score = weighted_score / total_weight if total_weight > 0 else 0
        # One kind of evidence that is not unique to a person (a phone line, a
        # name, a company) cannot make a match on its own
        if len(kinds_compared) < 2 and not unique_field_agrees:
            final_score = min(final_score, SINGLE_FIELD_CAP)
        return final_score, breakdown

    def _field_similarity(self, val_a: str, val_b: str, field_key: str) -> float:
        """Compute similarity for a specific field type."""
        a, b = val_a.lower().strip(), val_b.lower().strip()
        if field_key == "phone":
            digits_a, digits_b = _digits(a), _digits(b)
            if not digits_a or not digits_b:
                return 0.0
            if digits_a == digits_b:
                return 1.0
            # The same number written with and without a country code
            shorter, longer = sorted((digits_a, digits_b), key=len)
            if len(shorter) >= 10 and longer.endswith(shorter):
                return 1.0
            return 0.0
        if field_key in ("email", "linkedin", "domain"):
            # These should be near-exact
            if field_key == "linkedin":
                a, b = a.rstrip("/"), b.rstrip("/")
            if a == b:
                return 1.0
            # Partial match for email (same domain)
            if field_key == "email" and "@" in a and "@" in b:
                if a.split("@")[-1] == b.split("@")[-1]:
                    return 0.3
            return 0.0
        # Fuzzy match for names, companies, titles
        return fuzz.ratio(a, b) / 100.0

    def _get_field_value(self, record: dict, field_key: str) -> str | None:
        """Get field value from record, trying various column name patterns.

        Columns added by this engine (email_category, phone_valid, title_seniority)
        are never read as the field itself.
        """
        # Direct match
        if field_key in record:
            return _cell(record[field_key])

        # Pattern match
        for key, val in record.items():
            name = str(key).lower()
            if field_key in name and not is_derived(key) and not _is_flag_column(name, field_key):
                found = _cell(val)
                if found:
                    return found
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
        """Create blocking groups to reduce pairwise comparisons.

        Each block holds (position, index label, record) for the rows in it.
        """
        blocks = {}

        emails = email_columns(df)
        email_col = emails[0] if emails else None
        phones = phone_columns(df)
        phone_col = phones[0] if phones else None
        last_name_cols = [c for c in df.columns if "last" in str(c).lower() and "name" in str(c).lower()]

        for position, (label, record) in enumerate(zip(df.index, df.to_dict("records"))):
            block_keys = set()

            # Block by email domain
            if email_col is not None:
                email = text(record.get(email_col)).lower()
                if "@" in email:
                    block_keys.add(f"domain:{email.split('@')[-1]}")

            # Block by first letter of last name
            for col in last_name_cols:
                name = text(record.get(col))
                if name:
                    block_keys.add(f"name:{name[0].lower()}")

            # Block by phone number (last ten digits)
            if phone_col is not None:
                digits = _digits(_cell(record.get(phone_col)) or "")
                if len(digits) >= 7:
                    block_keys.add(f"phone:{digits[-10:]}")

            if not block_keys:
                block_keys.add("_default")

            for key in block_keys:
                blocks.setdefault(key, []).append((position, label, record))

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


_FLAG_WORDS = (
    "valid", "status", "category", "type", "score", "count", "source", "verified", "confidence", "seniority",
    "department", "size", "is_", "has_", "country", "carrier", "format", "risk", "note", "reason", "date",
    "domain", "ext",
)


def _is_flag_column(name: str, field_key: str) -> bool:
    """True when a column describes the field (email_status, phone_type) instead of holding it."""
    rest = name.replace(field_key, "")
    return any(word in rest for word in _FLAG_WORDS)
