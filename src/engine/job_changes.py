"""Job change detection: compare contacts against an earlier snapshot of their roles."""

from __future__ import annotations

from datetime import datetime

import pandas as pd
from rapidfuzz import fuzz

from engine.columns import company_columns, email_columns, is_derived, seniority_key, text, title_column
from engine.title_standardization import classify_title, has_keyword

# Seniority ranks, lowest to highest
_RANK = {"junior": 0, "mid": 1, "senior": 2, "manager": 3, "director": 4, "vp": 5, "c_level": 6}
_SENIOR_WORDS = ["senior", "sr", "principal", "staff"]


def _title_rank(title: str) -> float:
    """Seniority of a title as a number. A "senior" or "lead" prefix adds half a step inside a level."""
    level = seniority_key(classify_title(title)["seniority"]) or "mid"
    rank = float(_RANK.get(level, 1))
    if level not in ("senior",) and has_keyword(title, _SENIOR_WORDS):
        rank += 0.5
    return rank


class JobChangeDetector:
    """Detects job changes by comparing current data against historical snapshots."""

    def __init__(self):
        self.historical: dict[str, dict] = {}  # email -> last known {title, company}
        self.changes: list[dict] = []

    def load_baseline(self, df: pd.DataFrame):
        """Load baseline data (current known roles)."""
        email_col = self._find_col(df, "email")
        title_col = self._find_col(df, "title")
        company_col = self._find_col(df, "company")

        if not email_col:
            return

        for record in df.to_dict("records"):
            email = text(record.get(email_col)).lower()
            if not email:
                continue

            self.historical[email] = {
                "title": text(record.get(title_col)) if title_col else "",
                "company": text(record.get(company_col)) if company_col else "",
                "last_seen": datetime.now().isoformat(),
            }

    def detect_changes(self, df: pd.DataFrame) -> list[dict]:
        """Compare new data against baseline to find job changes.

        A title or company that is missing on either side is not a change.
        """
        email_col = self._find_col(df, "email")
        title_col = self._find_col(df, "title")
        company_col = self._find_col(df, "company")

        if not email_col:
            return []

        detected = []

        for record in df.to_dict("records"):
            email = text(record.get(email_col)).lower()
            if not email or email not in self.historical:
                continue

            prev = self.historical[email]
            curr_title = text(record.get(title_col)) if title_col else ""
            curr_company = text(record.get(company_col)) if company_col else ""

            change = self._compare(email, prev, curr_title, curr_company)
            if change:
                detected.append(change)
                self.changes.append(change)

                # Update baseline. A value that is missing now keeps the last known one.
                self.historical[email] = {
                    "title": curr_title or prev.get("title", ""),
                    "company": curr_company or prev.get("company", ""),
                    "last_seen": datetime.now().isoformat(),
                }

        return detected

    def _compare(self, email: str, prev: dict, curr_title: str,
                 curr_company: str) -> dict | None:
        """Compare previous and current role for a contact."""
        prev_title = text(prev.get("title", ""))
        prev_company = text(prev.get("company", ""))
        curr_title = text(curr_title)
        curr_company = text(curr_company)

        title_changed = False
        company_changed = False

        # Title change (fuzzy comparison to handle minor variations)
        if prev_title and curr_title:
            title_sim = fuzz.ratio(prev_title.lower(), curr_title.lower())
            title_changed = title_sim < 80

        # Company change
        if prev_company and curr_company:
            company_sim = fuzz.ratio(prev_company.lower(), curr_company.lower())
            company_changed = company_sim < 80

        if not title_changed and not company_changed:
            return None

        change_type = "unknown"
        if company_changed and title_changed:
            change_type = "new_company_new_role"
        elif company_changed:
            change_type = "new_company"
        elif title_changed:
            # Determine if promotion, lateral, or demotion
            change_type = self._classify_title_change(prev_title, curr_title)

        return {
            "email": email,
            "change_type": change_type,
            "previous_title": prev_title,
            "current_title": curr_title,
            "previous_company": prev_company,
            "current_company": curr_company,
            "detected_at": datetime.now().isoformat(),
            "signal_strength": "high" if company_changed else "medium",
        }

    def _classify_title_change(self, prev: str, curr: str) -> str:
        """Classify a title change by seniority rank: promotion, role_change (a step down) or lateral_move."""
        prev_level = _title_rank(prev)
        curr_level = _title_rank(curr)

        if curr_level > prev_level:
            return "promotion"
        elif curr_level < prev_level:
            return "role_change"
        return "lateral_move"

    def get_changes(self, limit: int = 50) -> list[dict]:
        return self.changes[-limit:]

    def get_stats(self) -> dict:
        by_type = {}
        for c in self.changes:
            t = c["change_type"]
            by_type[t] = by_type.get(t, 0) + 1

        return {
            "contacts_tracked": len(self.historical),
            "total_changes_detected": len(self.changes),
            "by_type": by_type,
        }

    def _find_col(self, df: pd.DataFrame, keyword: str) -> str | None:
        """Find the source column for "email", "title" or "company" (never a column this engine added)."""
        if keyword == "email":
            found = email_columns(df)
            if found:
                return found[0]
        elif keyword == "title":
            found = title_column(df)
            if found is not None:
                return found
        elif keyword == "company":
            found = company_columns(df)
            if found:
                return found[0]
        for col in df.columns:
            if keyword in str(col).lower() and not is_derived(col):
                return col
        return None
