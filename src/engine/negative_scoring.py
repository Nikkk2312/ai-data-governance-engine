"""Negative scoring: subtract points for poor-fit signals and disqualifiers.

Penalties are points on a 0 to 100 scale. A score stored as a fraction
(``icp_score``) is scaled to 0 to 100 before the penalty is applied. A record
with no score keeps no score: none is made up.
"""

from __future__ import annotations

import re

import pandas as pd

from engine.columns import (
    as_percent, company_columns, email_columns, is_derived, is_filled, text, title_column,
)
from engine.title_standardization import has_keyword


# Mailbox names that belong to a team or a function, not to one person
ROLE_MAILBOXES = {"info", "admin", "support", "sales", "marketing", "contact", "hello", "team",
                  "office", "noreply", "donotreply", "billing", "accounts", "help", "enquiries",
                  "inquiries", "webmaster", "postmaster", "careers", "jobs", "press", "media"}
# Words that may follow a role mailbox name without making it a person ("sales.emea@")
_ROLE_SUFFIXES = {"team", "desk", "dept", "group", "global", "us", "uk", "eu", "emea", "apac", "latam"}

FREE_MAIL_DOMAINS = {"gmail.com", "yahoo.com", "hotmail.com", "outlook.com",
                     "aol.com", "mail.com", "protonmail.com", "icloud.com"}


def is_role_mailbox(email: str) -> bool:
    """True when the part before the @ is a role name such as "sales" or "no-reply".

    The whole mailbox name is read, so "salesh@" and "infotech.lead@" are not
    role addresses, while "sales@", "info2@" and "sales.emea@" are.
    """
    local = text(email).lower().split("@")[0].split("+")[0]
    if not local:
        return False
    joined = re.sub(r"[._\-]", "", local).rstrip("0123456789")
    if joined in ROLE_MAILBOXES:
        return True
    tokens = [t for t in re.split(r"[._\-]", local) if t]
    if not tokens or tokens[0].rstrip("0123456789") not in ROLE_MAILBOXES:
        return False
    return all(t.isdigit() or t in ROLE_MAILBOXES or t in _ROLE_SUFFIXES for t in tokens[1:])


class NegativeSignal:
    """A negative scoring signal that subtracts from lead scores."""

    def __init__(self, name: str, field: str, condition: str, value=None,
                 penalty: float = -10, reason: str = ""):
        self.name = name
        self.field = field
        # contains (any part of the text), contains_word (whole word or phrase), equals,
        # is_empty, below, role_based, free_email, competitor
        self.condition = condition
        self.value = value
        self.penalty = penalty  # Negative number
        self.reason = reason or f"Negative signal: {name}"

    def evaluate(self, record: dict, columns: list, column=None) -> tuple[bool, float]:
        """Evaluate if this negative signal fires for a record.

        ``column`` names the record key to read. When it is left out the key
        is looked up from the signal's field name.
        """
        col = column if column is not None else self._find_col(record, columns)
        if col is None:
            return False, 0

        val = record.get(col)
        if not is_filled(val):
            if self.condition == "is_empty":
                return True, self.penalty
            return False, 0

        val_str = text(val).lower()

        if self.condition == "contains":
            if is_filled(self.value) and text(self.value).lower() in val_str:
                return True, self.penalty

        elif self.condition == "contains_word":
            words = self.value if isinstance(self.value, (list, tuple, set)) else [self.value]
            if has_keyword(val_str, [text(w) for w in words if is_filled(w)]):
                return True, self.penalty

        elif self.condition == "equals":
            if is_filled(self.value) and val_str == text(self.value).lower():
                return True, self.penalty

        elif self.condition == "below":
            try:
                if float(val) < float(self.value):
                    return True, self.penalty
            except (ValueError, TypeError):
                pass

        elif self.condition == "role_based":
            if "@" in val_str and is_role_mailbox(val_str):
                return True, self.penalty

        elif self.condition == "free_email":
            if "@" in val_str:
                domain = val_str.split("@")[-1]
                if domain in FREE_MAIL_DOMAINS:
                    return True, self.penalty

        elif self.condition == "competitor":
            values = self.value if isinstance(self.value, (list, tuple, set)) else [self.value]
            competitors = [text(c).lower() for c in values if is_filled(c)]
            if any(c in val_str for c in competitors):
                return True, self.penalty

        return False, 0

    def _find_col(self, record: dict, columns: list) -> str | None:
        """The record key for this signal's field: the exact name, then a source column holding it."""
        if self.field in record:
            return self.field
        wanted = str(self.field).lower()
        for col in columns:
            if str(col).lower() == wanted:
                return col
        for col in columns:
            if wanted in str(col).lower() and not is_derived(col):
                return col
        return None

    def column_in(self, df: pd.DataFrame) -> str | None:
        """The DataFrame column this signal reads, found with the shared column helpers."""
        by_name = {str(c).lower(): c for c in df.columns}
        wanted = str(self.field).lower()
        if wanted in by_name:
            return by_name[wanted]
        if wanted == "email":
            found = email_columns(df)
            return found[0] if found else None
        if wanted == "title":
            return title_column(df)
        if wanted == "company":
            found = company_columns(df)
            return found[0] if found else None
        for col in df.columns:
            if wanted in str(col).lower() and not is_derived(col):
                return col
        return None

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "field": self.field,
            "condition": self.condition,
            "value": self.value,
            "penalty": self.penalty,
            "reason": self.reason,
        }


class NegativeScoringEngine:
    """Manages negative scoring signals and applies penalties."""

    def __init__(self):
        self.signals: list[NegativeSignal] = []
        self._load_defaults()

    def _load_defaults(self):
        """Load default negative signals for GTM."""
        self.signals = [
            NegativeSignal("free_email", "email", "free_email", penalty=-15,
                          reason="Using free email (not business)"),
            NegativeSignal("role_based_email", "email", "role_based", penalty=-20,
                          reason="Role-based email address"),
            NegativeSignal("missing_company", "company", "is_empty", penalty=-10,
                          reason="No company name"),
            NegativeSignal("missing_title", "title", "is_empty", penalty=-5,
                          reason="No job title"),
            NegativeSignal("student_title", "title", "contains_word", "student", penalty=-25,
                          reason="Student (not buyer)"),
            NegativeSignal("intern_title", "title", "contains_word", "intern", penalty=-20,
                          reason="Intern (not decision maker)"),
            NegativeSignal("low_employee_count", "employee", "below", 10, penalty=-10,
                          reason="Very small company (<10 employees)"),
            NegativeSignal("competitor_domain", "email", "competitor",
                          ["competitor.com"], penalty=-50,
                          reason="Competitor email domain"),
        ]

    def add_signal(self, name: str, field: str, condition: str, value=None,
                   penalty: float = -10, reason: str = "") -> NegativeSignal:
        """Add a custom negative signal."""
        signal = NegativeSignal(name, field, condition, value, penalty, reason)
        self.signals.append(signal)
        return signal

    def apply_negative_scoring(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        """Apply all negative signals to the DataFrame.

        Adds ``negative_score``, ``negative_reasons`` and
        ``negative_signal_count``. When the data has a score column,
        ``adjusted_score`` is that score on a 0 to 100 scale plus the penalty.
        A record with no score gets no adjusted score.
        """
        df = df.copy()
        columns = list(df.columns)
        signal_columns = {signal.name: signal.column_in(df) for signal in self.signals}

        penalties = []
        reasons_col = []
        counts = []
        signal_hits = {s.name: 0 for s in self.signals}

        for record in df.to_dict("records"):
            record_penalties = 0
            record_reasons = []

            for signal in self.signals:
                column = signal_columns[signal.name]
                if column is None:
                    continue
                fired, penalty = signal.evaluate(record, columns, column)
                if fired:
                    record_penalties += penalty
                    record_reasons.append(signal.reason)
                    signal_hits[signal.name] += 1

            penalties.append(float(record_penalties))
            reasons_col.append("; ".join(record_reasons))
            counts.append(len(record_reasons))

        total_penalties = pd.Series(penalties, index=df.index, dtype=float)
        df["negative_score"] = total_penalties
        df["negative_reasons"] = pd.Series(reasons_col, index=df.index, dtype=object)
        df["negative_signal_count"] = pd.Series(counts, index=df.index, dtype=int)

        # Apply to existing score if present
        score_col = self._find_score_col(df)
        if score_col:
            base = pd.Series([as_percent(v) for v in df[score_col].tolist()], index=df.index, dtype=float)
            df["adjusted_score"] = (base + total_penalties).clip(0, 100).round(2)

        penalized = total_penalties < 0
        report = {
            "records_penalized": int(penalized.sum()),
            "total_penalty_points": round(float(total_penalties.sum()), 1),
            "avg_penalty": round(float(total_penalties[penalized].mean()), 1) if penalized.any() else 0,
            "signal_hits": {k: v for k, v in signal_hits.items() if v > 0},
            "most_common_signals": sorted(signal_hits.items(), key=lambda x: -x[1])[:5],
            "score_column": score_col,
            "adjusted_score_scale": "0-100" if score_col else None,
            "records_without_score": int(df["adjusted_score"].isna().sum()) if score_col else len(df),
        }

        return df, report

    def list_signals(self) -> list[dict]:
        return [s.to_dict() for s in self.signals]

    def get_stats(self) -> dict:
        return {
            "total_signals": len(self.signals),
            "signals": [s.name for s in self.signals],
            "total_penalty_range": sum(s.penalty for s in self.signals),
        }

    def _find_score_col(self, df: pd.DataFrame) -> str | None:
        """The score the penalty is applied to: icp_score, lead_score or score, then any numeric score column."""
        by_name = {str(c).lower(): c for c in df.columns}
        for name in ("icp_score", "lead_score", "score"):
            if name in by_name:
                return by_name[name]
        for col in df.columns:
            lower = str(col).lower()
            if "score" not in lower or "negative" in lower or "adjusted" in lower:
                continue
            if lower.startswith("icp_") or is_derived(col):
                continue
            if pd.api.types.is_numeric_dtype(df[col].dtype) and not pd.api.types.is_bool_dtype(df[col].dtype):
                return col
        return None
