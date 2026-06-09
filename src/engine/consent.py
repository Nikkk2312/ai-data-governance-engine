"""Consent management — track opt-in/opt-out status per contact per channel."""

from __future__ import annotations

from datetime import datetime

import pandas as pd


class ConsentRecord:
    """A single consent decision for a contact."""

    def __init__(self, email: str, channel: str, status: str,
                 source: str = "import", ip_address: str = None):
        self.email = email.lower().strip()
        self.channel = channel  # email, sms, phone, mail, advertising
        self.status = status  # opted_in, opted_out, unknown, pending
        self.source = source  # form, api, import, manual, dsar
        self.ip_address = ip_address
        self.timestamp = datetime.now().isoformat()
        self.history: list[dict] = [{
            "status": status,
            "source": source,
            "timestamp": self.timestamp,
        }]

    def update(self, new_status: str, source: str = "api"):
        """Update consent status (appends to history)."""
        self.status = new_status
        self.source = source
        self.timestamp = datetime.now().isoformat()
        self.history.append({
            "status": new_status,
            "source": source,
            "timestamp": self.timestamp,
        })

    def to_dict(self) -> dict:
        return {
            "email": self.email,
            "channel": self.channel,
            "status": self.status,
            "source": self.source,
            "last_updated": self.timestamp,
            "history_count": len(self.history),
        }


class ConsentManager:
    """Manages consent records across all contacts and channels."""

    CHANNELS = ["email", "sms", "phone", "mail", "advertising"]
    STATUSES = ["opted_in", "opted_out", "unknown", "pending"]

    def __init__(self):
        # Key: (email, channel) -> ConsentRecord
        self.records: dict[tuple[str, str], ConsentRecord] = {}

    def record_consent(self, email: str, channel: str, status: str,
                       source: str = "api", ip_address: str = None) -> ConsentRecord:
        """Record or update consent for a contact/channel."""
        key = (email.lower().strip(), channel)

        if key in self.records:
            self.records[key].update(status, source)
        else:
            self.records[key] = ConsentRecord(email, channel, status, source, ip_address)

        return self.records[key]

    def record_bulk_opt_in(self, emails: list[str], channel: str = "email",
                           source: str = "import") -> int:
        """Bulk opt-in for a list of emails."""
        count = 0
        for email in emails:
            self.record_consent(email, channel, "opted_in", source)
            count += 1
        return count

    def record_bulk_opt_out(self, emails: list[str], channel: str = "email",
                            source: str = "unsubscribe") -> int:
        """Bulk opt-out for a list of emails."""
        count = 0
        for email in emails:
            self.record_consent(email, channel, "opted_out", source)
            count += 1
        return count

    def check_consent(self, email: str, channel: str = "email") -> dict:
        """Check consent status for a specific contact/channel."""
        key = (email.lower().strip(), channel)
        record = self.records.get(key)

        if not record:
            return {"email": email, "channel": channel, "status": "unknown", "can_contact": False}

        return {
            "email": email,
            "channel": channel,
            "status": record.status,
            "can_contact": record.status == "opted_in",
            "last_updated": record.timestamp,
            "source": record.source,
        }

    def get_contact_consents(self, email: str) -> list[dict]:
        """Get all consent records for a contact across all channels."""
        email_lower = email.lower().strip()
        consents = []
        for (e, channel), record in self.records.items():
            if e == email_lower:
                consents.append(record.to_dict())
        return consents

    def apply_to_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add consent status columns to a DataFrame."""
        df = df.copy()

        # Find email column
        email_col = None
        for col in df.columns:
            if "email" in col.lower():
                email_col = col
                break

        if not email_col:
            return df

        # Add consent columns
        for channel in self.CHANNELS:
            col_name = f"consent_{channel}"
            df[col_name] = df[email_col].apply(
                lambda e: self._get_status(e, channel) if pd.notna(e) else "unknown"
            )

        # Add can_contact flag
        df["can_contact_email"] = df.get("consent_email", pd.Series("unknown")).apply(
            lambda s: s == "opted_in"
        )

        return df

    def filter_contactable(self, df: pd.DataFrame, channel: str = "email") -> pd.DataFrame:
        """Filter DataFrame to only include contacts who opted in."""
        email_col = None
        for col in df.columns:
            if "email" in col.lower():
                email_col = col
                break

        if not email_col:
            return df

        mask = df[email_col].apply(
            lambda e: self._get_status(e, channel) == "opted_in" if pd.notna(e) else False
        )
        return df[mask]

    def _get_status(self, email, channel: str) -> str:
        key = (str(email).lower().strip(), channel)
        record = self.records.get(key)
        return record.status if record else "unknown"

    def get_stats(self) -> dict:
        by_channel = {}
        by_status = {}

        for (email, channel), record in self.records.items():
            by_channel[channel] = by_channel.get(channel, 0) + 1
            by_status[record.status] = by_status.get(record.status, 0) + 1

        return {
            "total_records": len(self.records),
            "unique_contacts": len(set(e for e, _ in self.records.keys())),
            "by_channel": by_channel,
            "by_status": by_status,
            "opt_in_rate": round(
                by_status.get("opted_in", 0) / len(self.records), 3
            ) if self.records else 0,
        }

    def export_preferences(self) -> list[dict]:
        """Export all consent records."""
        return [r.to_dict() for r in self.records.values()]
