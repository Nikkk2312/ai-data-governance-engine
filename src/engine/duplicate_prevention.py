"""Duplicate check at point of entry: compare one new record with the existing data.

Three checks, in this order: exact email, similar name (with company when
both sides have one), same phone digits. A missing value never matches
anything, including another missing value.
"""

from __future__ import annotations

import re
from datetime import datetime

import pandas as pd
from rapidfuzz import fuzz

from engine.columns import company_columns, email_columns, phone_columns, text

_EMAIL_KEYS = ("email", "email_address", "work_email", "business_email", "e-mail", "primary_email")
_FULL_NAME_KEYS = ("full_name", "fullname", "name", "contact_name", "full name")
_FIRST_NAME_KEYS = ("first_name", "firstname", "first name", "first", "given_name")
_LAST_NAME_KEYS = ("last_name", "lastname", "last name", "last", "surname", "family_name")
_COMPANY_KEYS = ("company", "company_name", "organization", "organisation", "account", "account_name", "employer")
_PHONE_KEYS = ("phone", "phone_number", "mobile", "mobile_phone", "telephone", "work_phone", "cell")


def _record_value(record: dict, keys: tuple) -> str:
    """First filled value of the record under any of the given keys (case ignored)."""
    by_name = {str(k).lower(): v for k, v in record.items()}
    for key in keys:
        value = text(by_name.get(key))
        if value:
            return value
    return ""


def _named_column(df: pd.DataFrame, names: tuple):
    by_name = {str(c).lower(): c for c in reversed(list(df.columns))}
    for name in names:
        if name in by_name:
            return by_name[name]
    return None


def _phone_digits(value) -> str:
    """Digits of a phone value. A number read as a float ("4155550101.0") loses the ".0"."""
    raw = text(value)
    if re.fullmatch(r"\+?\d+\.0", raw):
        raw = raw[:-2]
    return re.sub(r"\D", "", raw)


def _row_label(label):
    """An index label that is safe to return as JSON."""
    if isinstance(label, bool):
        return str(label)
    if hasattr(label, "item"):
        label = label.item()
    return label if isinstance(label, (int, str)) else str(label)


class DuplicateBlocker:
    """Checks new records against existing data and recommends allow, warn, review or block."""

    def __init__(self, email_threshold: float = 100, name_threshold: float = 85,
                 company_threshold: float = 80):
        self.email_threshold = email_threshold
        self.name_threshold = name_threshold
        self.company_threshold = company_threshold
        self.blocked_log: list[dict] = []  # one entry per check that found a duplicate
        self.total_checks = 0

    def _existing_names(self, df: pd.DataFrame) -> list[str] | None:
        """Lower-case full names of the existing rows, or None when there is no name column."""
        full_col = _named_column(df, _FULL_NAME_KEYS)
        if full_col is not None:
            return [text(v).lower() for v in df[full_col]]
        first_col = _named_column(df, _FIRST_NAME_KEYS)
        last_col = _named_column(df, _LAST_NAME_KEYS)
        if first_col is None and last_col is None:
            return None
        firsts = [text(v) for v in df[first_col]] if first_col is not None else [""] * len(df)
        lasts = [text(v) for v in df[last_col]] if last_col is not None else [""] * len(df)
        return [f"{first} {last}".strip().lower() for first, last in zip(firsts, lasts)]

    def check_record(self, record: dict, existing_df: pd.DataFrame) -> dict:
        """Check if a record would be a duplicate of existing data.

        Returns a dict with is_duplicate, confidence, matches, and recommendation.
        Each match has "index" (the row label) and "position" (the row number).
        """
        self.total_checks += 1
        record = record or {}
        if existing_df is None or len(existing_df) == 0:
            return {"is_duplicate": False, "confidence": 0, "matches": [], "recommendation": "allow"}

        matches = []
        labels = list(existing_df.index)

        # Check email (exact match, every email column)
        email = _record_value(record, _EMAIL_KEYS).lower()
        if email:
            for email_col in email_columns(existing_df):
                same = existing_df[email_col].map(lambda v: text(v).lower() == email).to_numpy(dtype=bool)
                for position in same.nonzero()[0]:
                    matches.append({
                        "index": _row_label(labels[position]),
                        "position": int(position),
                        "match_type": "exact_email",
                        "confidence": 1.0,
                        "matched_value": email,
                    })

        # Check name + company (fuzzy)
        name = _record_value(record, _FULL_NAME_KEYS).lower()
        if not name:
            first = _record_value(record, _FIRST_NAME_KEYS)
            last = _record_value(record, _LAST_NAME_KEYS)
            name = f"{first} {last}".strip().lower() if first and last else ""
        company = _record_value(record, _COMPANY_KEYS).lower()

        if name and not matches:
            existing_names = self._existing_names(existing_df)
            company_cols = company_columns(existing_df)
            existing_companies = (
                [text(v).lower() for v in existing_df[company_cols[0]]] if company_cols else None
            )

            if existing_names is not None:
                for position, existing_name in enumerate(existing_names):
                    if not existing_name:
                        continue
                    name_score = fuzz.ratio(name, existing_name)
                    if name_score < self.name_threshold:
                        continue

                    # The company is compared only when both sides have one.
                    existing_company = existing_companies[position] if existing_companies else ""
                    company_known = bool(company and existing_company)
                    company_score = fuzz.ratio(company, existing_company) if company_known else 0

                    if company_score >= self.company_threshold or not company_known:
                        confidence = (name_score / 100 * 0.6 + company_score / 100 * 0.4)
                        matches.append({
                            "index": _row_label(labels[position]),
                            "position": position,
                            "match_type": "fuzzy_name_company",
                            "confidence": round(confidence, 3),
                            "name_score": name_score,
                            "company_score": company_score,
                        })

        # Check phone (same last 10 digits, every phone column)
        phone_digits = _phone_digits(_record_value(record, _PHONE_KEYS))
        if len(phone_digits) >= 7 and not matches:
            for phone_col in phone_columns(existing_df):
                for position, value in enumerate(existing_df[phone_col]):
                    existing_phone = _phone_digits(value)
                    if len(existing_phone) >= 7 and phone_digits[-10:] == existing_phone[-10:]:
                        matches.append({
                            "index": _row_label(labels[position]),
                            "position": position,
                            "match_type": "phone_match",
                            "confidence": 0.9,
                        })

        # Deduplicate matches by row
        seen_positions = set()
        unique_matches = []
        for m in matches:
            if m["position"] not in seen_positions:
                seen_positions.add(m["position"])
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
        """Counts over every check made, not only the ones that found a duplicate."""
        blocked = sum(1 for r in self.blocked_log if r["recommendation"] == "block")
        reviewed = sum(1 for r in self.blocked_log if r["recommendation"] == "review")
        warned = sum(1 for r in self.blocked_log if r["recommendation"] == "warn")

        return {
            "total_checks": self.total_checks,
            "blocked": blocked,
            "reviewed": reviewed,
            "warned": warned,
            "allowed": self.total_checks - blocked - reviewed - warned,
            "duplicates_found": len(self.blocked_log),
            "block_rate": round(blocked / self.total_checks, 3) if self.total_checks else 0,
        }

    def _find_col(self, df: pd.DataFrame, keyword: str) -> str | None:
        """Column for "email", "phone", "company" or "name". Exact names only, no substring search."""
        if keyword == "email":
            found = email_columns(df)
        elif keyword == "phone":
            found = phone_columns(df)
        elif keyword == "company":
            found = company_columns(df)
        elif keyword == "name":
            return _named_column(df, _FULL_NAME_KEYS)
        else:
            return _named_column(df, (str(keyword).lower(),))
        return found[0] if found else None
