"""Real-time duplicate prevention — block duplicates at point of entry."""

from __future__ import annotations

from datetime import datetime

import pandas as pd
from rapidfuzz import fuzz


class DuplicateBlocker:
    """Blocks duplicate records at point of entry by checking against existing data."""

    def __init__(self, email_threshold: float = 100, name_threshold: float = 85,
                 company_threshold: float = 80):
        self.email_threshold = email_threshold
        self.name_threshold = name_threshold
        self.company_threshold = company_threshold
        self.blocked_log: list[dict] = []

    def check_record(self, record: dict, existing_df: pd.DataFrame) -> dict:
        """Check if a record would be a duplicate of existing data.

        Returns a dict with is_duplicate, confidence, matches, and recommendation.
        """
        if existing_df is None or len(existing_df) == 0:
            return {"is_duplicate": False, "confidence": 0, "matches": [], "recommendation": "allow"}

        matches = []

        # Check email (exact match)
        email = str(record.get("email", "")).lower().strip()
        if email:
            email_col = self._find_col(existing_df, "email")
            if email_col:
                email_matches = existing_df[
                    existing_df[email_col].astype(str).str.lower().str.strip() == email
                ]
                for idx in email_matches.index:
                    matches.append({
                        "index": int(idx),
                        "match_type": "exact_email",
                        "confidence": 1.0,
                        "matched_value": email,
                    })

        # Check name + company (fuzzy)
        name = str(record.get("full_name", record.get("name", ""))).lower().strip()
        company = str(record.get("company", "")).lower().strip()

        if name and not matches:
            name_col = self._find_col(existing_df, "name")
            company_col = self._find_col(existing_df, "company")

            if name_col:
                for idx, row in existing_df.iterrows():
                    existing_name = str(row.get(name_col, "")).lower().strip()
                    name_score = fuzz.ratio(name, existing_name)

                    if name_score >= self.name_threshold:
                        company_score = 0
                        if company and company_col:
                            existing_company = str(row.get(company_col, "")).lower().strip()
                            company_score = fuzz.ratio(company, existing_company)

                        if company_score >= self.company_threshold or not company:
                            confidence = (name_score / 100 * 0.6 + company_score / 100 * 0.4)
                            matches.append({
                                "index": int(idx),
                                "match_type": "fuzzy_name_company",
                                "confidence": round(confidence, 3),
                                "name_score": name_score,
                                "company_score": company_score,
                            })

        # Check phone (exact)
        phone = str(record.get("phone", "")).strip()
        if phone and len(phone) > 6 and not matches:
            phone_col = self._find_col(existing_df, "phone")
            if phone_col:
                # Normalize for comparison
                phone_digits = "".join(c for c in phone if c.isdigit())
                for idx, row in existing_df.iterrows():
                    existing_phone = "".join(c for c in str(row.get(phone_col, "")) if c.isdigit())
                    if existing_phone and phone_digits[-10:] == existing_phone[-10:]:
                        matches.append({
                            "index": int(idx),
                            "match_type": "phone_match",
                            "confidence": 0.9,
                        })

        # Deduplicate matches by index
        seen_indices = set()
        unique_matches = []
        for m in matches:
            if m["index"] not in seen_indices:
                seen_indices.add(m["index"])
                unique_matches.append(m)

        is_duplicate = len(unique_matches) > 0
        max_confidence = max((m["confidence"] for m in unique_matches), default=0)

        recommendation = "allow"
        if max_confidence >= 0.95:
            recommendation = "block"
        elif max_confidence >= 0.7:
            recommendation = "review"
        elif max_confidence >= 0.5:
            recommendation = "warn"

        result = {
            "is_duplicate": is_duplicate,
            "confidence": round(max_confidence, 3),
            "matches": unique_matches[:5],
            "recommendation": recommendation,
            "checked_at": datetime.now().isoformat(),
        }

        if is_duplicate:
            self.blocked_log.append({
                "record_email": email,
                "recommendation": recommendation,
                "confidence": max_confidence,
                "timestamp": datetime.now().isoformat(),
            })

        return result

    def check_batch(self, records: list[dict], existing_df: pd.DataFrame) -> list[dict]:
        """Check a batch of records for duplicates."""
        results = []
        for record in records:
            results.append(self.check_record(record, existing_df))
        return results

    def get_stats(self) -> dict:
        """Get blocker statistics."""
        if not self.blocked_log:
            return {"total_checks": 0, "blocked": 0, "reviewed": 0, "allowed": 0}

        blocked = sum(1 for r in self.blocked_log if r["recommendation"] == "block")
        reviewed = sum(1 for r in self.blocked_log if r["recommendation"] == "review")
        warned = sum(1 for r in self.blocked_log if r["recommendation"] == "warn")

        return {
            "total_checks": len(self.blocked_log),
            "blocked": blocked,
            "reviewed": reviewed,
            "warned": warned,
            "block_rate": round(blocked / len(self.blocked_log), 3) if self.blocked_log else 0,
        }

    def _find_col(self, df: pd.DataFrame, keyword: str) -> str | None:
        for col in df.columns:
            if keyword in col.lower():
                return col
        return None
