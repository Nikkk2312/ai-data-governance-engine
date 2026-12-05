"""Consent management: track opt-in and opt-out status per contact and channel.

Records are kept in memory under the contact's email in lower case. A blank
or missing email is never stored. A contact with no record is "unknown" and
cannot be contacted.
"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from engine import columns as cols


def _clean_email(email) -> str:
    """The email in lower case, or an empty string when the value is missing."""
    return cols.text(email).lower()


class ConsentRecord:
    """A single consent decision for a contact."""

    def __init__(self, email: str, channel: str, status: str,
                 source: str = "import", ip_address: str = None):
        self.email = _clean_email(email)
        self.channel = channel  # email, sms, phone, mail, advertising
        self.status = status  # opted_in, opted_out, unknown, pending
        self.source = source  # form, api, import, manual, dsar
        self.ip_address = ip_address
        self.timestamp = datetime.now().isoformat()
        self.stored = True  # False for the reply to a request that could not be stored
        self.error: str | None = None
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
        data = {
            "email": self.email,
            "channel": self.channel,
            "status": self.status,
            "source": self.source,
            "last_updated": self.timestamp,
            "history_count": len(self.history),
            "stored": self.stored,
        }
        if self.error:
            data["error"] = self.error
        return data


class ConsentManager:
    """Manages consent records across all contacts and channels."""

    CHANNELS = ["email", "sms", "phone", "mail", "advertising"]
    STATUSES = ["opted_in", "opted_out", "unknown", "pending"]

    def __init__(self):
        # Key: (email, channel) -> ConsentRecord
        self.records: dict[tuple[str, str], ConsentRecord] = {}

    def record_consent(self, email: str, channel: str, status: str,
                       source: str = "api", ip_address: str = None) -> ConsentRecord:
        """Record or update consent for a contact/channel.

        With a blank or missing email nothing is stored. The record that
        comes back then has status "unknown", ``stored`` False and an error.
        """
        clean = _clean_email(email)
        if not clean:
            rejected = ConsentRecord("", channel, "unknown", source, ip_address)
            rejected.stored = False
            rejected.error = "email is required"
            return rejected

        key = (clean, channel)

        if key in self.records:
            self.records[key].update(status, source)
        else:
            self.records[key] = ConsentRecord(clean, channel, status, source, ip_address)

        return self.records[key]

    def record_bulk_opt_in(self, emails: list[str], channel: str = "email",
                           source: str = "import") -> int:
        """Bulk opt-in for a list of emails. Returns how many were stored (blank entries are skipped)."""
        count = 0
        for email in emails or []:
            if self.record_consent(email, channel, "opted_in", source).stored:
                count += 1
        return count

    def record_bulk_opt_out(self, emails: list[str], channel: str = "email",
                            source: str = "unsubscribe") -> int:
        """Bulk opt-out for a list of emails. Returns how many were stored (blank entries are skipped)."""
        count = 0
        for email in emails or []:
            if self.record_consent(email, channel, "opted_out", source).stored:
                count += 1
        return count

    def check_consent(self, email: str, channel: str = "email") -> dict:
        """Check consent status for a specific contact/channel."""
        key = (_clean_email(email), channel)
        record = self.records.get(key) if key[0] else None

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
        email_lower = _clean_email(email)
        if not email_lower:
            return []
        consents = []
        for (e, channel), record in self.records.items():
            if e == email_lower:
                consents.append(record.to_dict())
        return consents

    def apply_to_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add consent status columns to a DataFrame.

        Without an email column nothing is added and
        ``df.attrs["consent_error"]`` says why.
        """
        df = df.copy()
        df.attrs.pop("consent_error", None)

        email_col = cols.primary_email_column(df)
        if not email_col:
            df.attrs["consent_error"] = "No email column found"
            return df

        emails = df[email_col].tolist()

        # Add consent columns
        for channel in self.CHANNELS:
            col_name = f"consent_{channel}"
            df[col_name] = [self._get_status(e, channel) for e in emails]

        # Add can_contact flag
        df["can_contact_email"] = [status == "opted_in" for status in df["consent_email"]]

        return df

    def filter_contactable(self, df: pd.DataFrame, channel: str = "email") -> pd.DataFrame:
        """Filter DataFrame to only include contacts who opted in.

        Without an email column nobody can be shown to have opted in, so no
        rows are returned and ``attrs["consent_error"]`` on the result says why.
        """
        email_col = cols.primary_email_column(df)

        if not email_col:
            nobody = df.iloc[0:0].copy()
            nobody.attrs["consent_error"] = "No email column found"
            return nobody

        mask = np.array([self._get_status(e, channel) == "opted_in" for e in df[email_col]], dtype=bool)
        return df[mask]

    def _get_status(self, email, channel: str) -> str:
        clean = _clean_email(email)
        if not clean:
            return "unknown"
        record = self.records.get((clean, channel))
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
