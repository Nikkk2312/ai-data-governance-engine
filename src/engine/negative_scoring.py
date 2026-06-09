"""Negative scoring — subtract points for poor-fit signals and disqualifiers."""

from __future__ import annotations

from datetime import datetime

import pandas as pd


class NegativeSignal:
    """A negative scoring signal that subtracts from lead scores."""

    def __init__(self, name: str, field: str, condition: str, value=None,
                 penalty: float = -10, reason: str = ""):
        self.name = name
        self.field = field
        self.condition = condition  # contains, equals, is_empty, below, role_based, free_email, competitor
        self.value = value
        self.penalty = penalty  # Negative number
        self.reason = reason or f"Negative signal: {name}"

    def evaluate(self, record: dict, columns: list) -> tuple[bool, float]:
        """Evaluate if this negative signal fires for a record."""
        col = self._find_col(record, columns)
        if not col:
            return False, 0

        val = record.get(col)
        if val is None or (isinstance(val, float) and pd.isna(val)):
            if self.condition == "is_empty":
                return True, self.penalty
            return False, 0

        val_str = str(val).lower().strip()

        if self.condition == "contains":
            if str(self.value).lower() in val_str:
                return True, self.penalty

        elif self.condition == "equals":
            if val_str == str(self.value).lower():
                return True, self.penalty

        elif self.condition == "is_empty":
            if not val_str or val_str == "nan":
                return True, self.penalty

        elif self.condition == "below":
            try:
                if float(val) < float(self.value):
                    return True, self.penalty
            except (ValueError, TypeError):
                pass

        elif self.condition == "role_based":
            role_prefixes = ["info", "admin", "support", "sales", "marketing",
                           "contact", "hello", "team", "office", "noreply"]
            if any(val_str.startswith(p) for p in role_prefixes):
                return True, self.penalty

        elif self.condition == "free_email":
            free_domains = {"gmail.com", "yahoo.com", "hotmail.com", "outlook.com",
                          "aol.com", "mail.com", "protonmail.com", "icloud.com"}
            if "@" in val_str:
                domain = val_str.split("@")[-1]
                if domain in free_domains:
                    return True, self.penalty

        elif self.condition == "competitor":
            competitors = [str(c).lower() for c in (self.value if isinstance(self.value, list) else [self.value])]
            if any(c in val_str for c in competitors):
                return True, self.penalty

        return False, 0

    def _find_col(self, record: dict, columns: list) -> str | None:
        if self.field in record:
            return self.field
        for col in columns:
            if self.field in col.lower():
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
            NegativeSignal("student_title", "title", "contains", "student", penalty=-25,
                          reason="Student (not buyer)"),
            NegativeSignal("intern_title", "title", "contains", "intern", penalty=-20,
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
        """Apply all negative signals to the DataFrame."""
        df = df.copy()
        columns = list(df.columns)

        total_penalties = pd.Series(0.0, index=df.index)
        signal_hits = {s.name: 0 for s in self.signals}
        reasons_col = []

        for idx, row in df.iterrows():
            record = row.to_dict()
            record_penalties = 0
            record_reasons = []

            for signal in self.signals:
                fired, penalty = signal.evaluate(record, columns)
                if fired:
                    record_penalties += penalty
                    record_reasons.append(signal.reason)
                    signal_hits[signal.name] += 1

            total_penalties.at[idx] = record_penalties
            reasons_col.append("; ".join(record_reasons) if record_reasons else "")

        df["negative_score"] = total_penalties
        df["negative_reasons"] = reasons_col
        df["negative_signal_count"] = df["negative_reasons"].apply(
            lambda x: len(x.split(";")) if x else 0
        )

        # Apply to existing score if present
        score_col = self._find_score_col(df)
        if score_col:
            df["adjusted_score"] = (pd.to_numeric(df[score_col], errors="coerce").fillna(50) + total_penalties).clip(0, 100)

        report = {
            "records_penalized": int((total_penalties < 0).sum()),
            "total_penalty_points": round(float(total_penalties.sum()), 1),
            "avg_penalty": round(float(total_penalties[total_penalties < 0].mean()), 1) if (total_penalties < 0).any() else 0,
            "signal_hits": {k: v for k, v in signal_hits.items() if v > 0},
            "most_common_signals": sorted(signal_hits.items(), key=lambda x: -x[1])[:5],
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
        for col in df.columns:
            if "icp_score" in col.lower():
                return col
        for col in df.columns:
            if "score" in col.lower() and "negative" not in col.lower() and "adjusted" not in col.lower():
                return col
        return None
