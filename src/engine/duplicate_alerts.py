"""Automatic duplicate alerts — notify when duplicate volume spikes."""

from __future__ import annotations

from datetime import datetime
from collections import deque

import pandas as pd
from rapidfuzz import fuzz


class DuplicateAlert:
    """A duplicate volume alert."""

    def __init__(self, alert_type: str, severity: str, message: str, details: dict):
        self.id = f"alert_{hash(message) % 100000:05d}"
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
        """Scan a DataFrame for duplicates and generate alerts."""
        email_col = self._find_col(df, "email")
        if not email_col:
            return {"error": "No email column found", "alerts": []}

        # Count exact duplicates
        emails = df[email_col].dropna().astype(str).str.lower().str.strip()
        dup_emails = emails[emails.duplicated(keep=False)]
        exact_dup_count = len(dup_emails) - len(dup_emails.drop_duplicates())
        dup_rate = exact_dup_count / len(df) if len(df) > 0 else 0

        # Check for fuzzy duplicates (sample-based for performance)
        fuzzy_candidates = 0
        sample_size = min(200, len(df))
        if sample_size > 10:
            name_col = self._find_col(df, "name")
            if name_col:
                sample = df.head(sample_size)
                names = sample[name_col].dropna().astype(str).tolist()
                for i in range(len(names)):
                    for j in range(i + 1, min(i + 20, len(names))):
                        if fuzz.ratio(names[i].lower(), names[j].lower()) > 85:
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
        if email_col:
            domains = emails.apply(lambda e: e.split("@")[-1] if "@" in e else "")
            domain_counts = domains.value_counts()
            for domain, count in domain_counts.head(5).items():
                domain_emails = emails[emails.str.endswith(f"@{domain}")]
                domain_dups = domain_emails[domain_emails.duplicated()].shape[0]
                if domain_dups > 5:
                    alert = DuplicateAlert(
                        "domain_concentration", "info",
                        f"Domain @{domain} has {domain_dups} duplicate emails",
                        {"domain": domain, "duplicates": domain_dups, "total": count},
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
        for col in df.columns:
            if keyword in col.lower():
                return col
        return None
