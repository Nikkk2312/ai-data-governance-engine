"""Duplicate alerts: raise an alert when the share of duplicate emails is high or jumps.

Exact duplicates are counted on the email column, ignoring blank cells.
Fuzzy candidates are counted on full names (a full-name column, or first
plus last name) in the first 200 rows. A first name alone is never compared.
"""

from __future__ import annotations

import uuid
from collections import deque
from datetime import datetime

import pandas as pd
from rapidfuzz import fuzz

from engine import columns as cols

_FULL_NAME_COLUMNS = ("full_name", "fullname", "full name", "name", "contact_name")
_FIRST_NAME_COLUMNS = ("first_name", "firstname", "first name", "first", "given_name")
_LAST_NAME_COLUMNS = ("last_name", "lastname", "last name", "last", "surname", "family_name")


def _named(df: pd.DataFrame, names: tuple) -> str | None:
    by_lower = {str(c).lower(): c for c in reversed(list(df.columns))}
    for name in names:
        if name in by_lower:
            return by_lower[name]
    return None


def _full_names(df: pd.DataFrame) -> list[str]:
    """Lower-case full names, one per row that has one. Empty when only first names exist."""
    full_col = _named(df, _FULL_NAME_COLUMNS)
    if full_col is not None:
        return [name for name in (cols.text(v).lower() for v in df[full_col]) if name]

    first_col = _named(df, _FIRST_NAME_COLUMNS)
    last_col = _named(df, _LAST_NAME_COLUMNS)
    if first_col is None or last_col is None:
        return []
    names = []
    for first, last in zip(df[first_col], df[last_col]):
        first, last = cols.text(first).lower(), cols.text(last).lower()
        if first and last:
            names.append(f"{first} {last}")
    return names


class DuplicateAlert:
    """A duplicate volume alert."""

    def __init__(self, alert_type: str, severity: str, message: str, details: dict):
        # A random id: two alerts with the same message are still two alerts.
        self.id = f"alert_{uuid.uuid4().hex[:12]}"
        self.alert_type = alert_type
        self.severity = severity  # critical, warning, info
        self.message = message
        self.details = details
        self.created_at = datetime.now().isoformat()
        self.acknowledged = False

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "alert_type": self.alert_type,
            "severity": self.severity,
            "message": self.message,
            "details": self.details,
            "created_at": self.created_at,
            "acknowledged": self.acknowledged,
        }


class DuplicateAlertEngine:
    """Monitors duplicate rates and triggers alerts on spikes."""

    def __init__(self):
        self.alerts: list[DuplicateAlert] = []
        self.history: deque = deque(maxlen=100)
        self.thresholds = {
            "critical_dup_rate": 0.20,   # >20% duplicates = critical
            "warning_dup_rate": 0.10,    # >10% = warning
            "spike_multiplier": 2.0,     # 2x baseline = spike alert
            "new_duplicates_critical": 50,
        }
        self.baseline_dup_rate: float = 0.05

    def scan_for_duplicates(self, df: pd.DataFrame) -> dict:
        """Scan a DataFrame for duplicates and generate alerts.

        Blank email cells are not emails, so they never count as duplicates
        of each other. The rate is extra copies divided by all rows.
        """
        email_col = cols.primary_email_column(df)
        if not email_col:
            return {"error": "No email column found", "alerts": []}

        # Count exact duplicates among the filled emails
        emails = pd.Series([e for e in (cols.text(v).lower() for v in df[email_col]) if e], dtype=object)
        exact_dup_count = int(emails.duplicated().sum())
        dup_rate = exact_dup_count / len(df) if len(df) > 0 else 0.0

        # Check for fuzzy duplicates (sample-based for performance)
        fuzzy_candidates = 0
        sample_size = min(200, len(df))
        if sample_size > 10:
            names = _full_names(df.head(sample_size))
            for i in range(len(names)):
                for j in range(i + 1, min(i + 20, len(names))):
                    if fuzz.ratio(names[i], names[j]) > 85:
                        fuzzy_candidates += 1

        # Record history
        self.history.append({
            "timestamp": datetime.now().isoformat(),
            "dup_rate": round(dup_rate, 4),
            "exact_dups": exact_dup_count,
            "fuzzy_candidates": fuzzy_candidates,
            "total_records": len(df),
        })

        # Generate alerts
        new_alerts = []

        if dup_rate >= self.thresholds["critical_dup_rate"]:
            alert = DuplicateAlert(
                "high_dup_rate", "critical",
                f"Critical: {dup_rate:.1%} duplicate rate ({exact_dup_count} duplicates in {len(df)} records)",
                {"dup_rate": dup_rate, "exact_dups": exact_dup_count},
            )
            new_alerts.append(alert)

        elif dup_rate >= self.thresholds["warning_dup_rate"]:
            alert = DuplicateAlert(
                "elevated_dup_rate", "warning",
                f"Warning: {dup_rate:.1%} duplicate rate detected",
                {"dup_rate": dup_rate, "exact_dups": exact_dup_count},
            )
            new_alerts.append(alert)

        # Check for spike vs baseline
        if dup_rate > self.baseline_dup_rate * self.thresholds["spike_multiplier"]:
            alert = DuplicateAlert(
                "dup_spike", "warning",
                f"Duplicate rate spike: {dup_rate:.1%} vs baseline {self.baseline_dup_rate:.1%}",
                {"current_rate": dup_rate, "baseline_rate": self.baseline_dup_rate,
                 "multiplier": round(dup_rate / self.baseline_dup_rate, 1) if self.baseline_dup_rate > 0 else 0},
            )
            new_alerts.append(alert)

        # Check for domain concentration
        by_domain: dict[str, list[str]] = {}
        for email in emails:
            if "@" in email:
                domain = email.rsplit("@", 1)[1]
                if domain:
                    by_domain.setdefault(domain, []).append(email)
        largest = sorted(by_domain.items(), key=lambda item: -len(item[1]))[:5]
        for domain, domain_emails in largest:
            domain_dups = len(domain_emails) - len(set(domain_emails))
            if domain_dups > 5:
                alert = DuplicateAlert(
                    "domain_concentration", "info",
                    f"Domain @{domain} has {domain_dups} duplicate emails",
                    {"domain": domain, "duplicates": domain_dups, "total": len(domain_emails)},
                )
                new_alerts.append(alert)

        self.alerts.extend(new_alerts)

        # Update baseline (rolling average)
        if len(self.history) > 5:
            rates = [h["dup_rate"] for h in list(self.history)[-10:]]
            self.baseline_dup_rate = sum(rates) / len(rates)

        return {
            "scan_complete": True,
            "total_records": len(df),
            "exact_duplicates": exact_dup_count,
            "duplicate_rate": round(dup_rate, 4),
            "fuzzy_candidates": fuzzy_candidates,
            "alerts_generated": len(new_alerts),
            "alerts": [a.to_dict() for a in new_alerts],
        }

    def acknowledge_alert(self, alert_id: str) -> bool:
        for alert in self.alerts:
            if alert.id == alert_id:
                alert.acknowledged = True
                return True
        return False

    def get_alerts(self, unacknowledged_only: bool = False) -> list[dict]:
        alerts = self.alerts
        if unacknowledged_only:
            alerts = [a for a in alerts if not a.acknowledged]
        return [a.to_dict() for a in alerts[-50:]]

    def get_trend(self) -> list[dict]:
        return list(self.history)

    def get_stats(self) -> dict:
        return {
            "total_alerts": len(self.alerts),
            "unacknowledged": sum(1 for a in self.alerts if not a.acknowledged),
            "baseline_dup_rate": round(self.baseline_dup_rate, 4),
            "scan_count": len(self.history),
            "thresholds": self.thresholds,
        }

    def _find_col(self, df: pd.DataFrame, keyword: str) -> str | None:
        """The column for a keyword: the exact name first, then the first name that contains it."""
        keyword = str(keyword).lower()
        for col in df.columns:
            if str(col).lower() == keyword:
                return col
        for col in df.columns:
            if keyword in str(col).lower():
                return col
        return None
