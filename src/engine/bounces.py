"""Bounce and suppression list management: track bad emails and opt-outs.

Emails are stored in lower case. A blank or missing email is never stored
and is never reported as suppressed. List types are accepted in both
spellings ("bounce" and "bounces", and so on).
"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from engine import columns as cols

# Every accepted spelling of a list type, and the one name used inside.
LIST_TYPES = {
    "bounce": "bounce", "bounces": "bounce",
    "optout": "optout", "optouts": "optout", "opt_out": "optout", "opt_outs": "optout",
    "opt-out": "optout", "unsubscribe": "optout", "unsubscribes": "optout",
    "complaint": "complaint", "complaints": "complaint",
}


def _clean_email(email) -> str:
    """The email in lower case, or an empty string when the value is missing."""
    return cols.text(email).lower()


def _list_type(list_type) -> str | None:
    return LIST_TYPES.get(cols.text(list_type).lower())


def _suppression_columns(df: pd.DataFrame, email_col: str) -> list:
    """The column asked for when it exists, otherwise every email column found in the data."""
    if email_col in df.columns:
        return [email_col]
    found = list(cols.email_columns(df))
    for col in list(found):
        twin = f"{col}_normalized"
        if twin in df.columns and twin not in found:
            found.append(twin)
    return found


def _row_flags(df: pd.DataFrame, suppression_list: "SuppressionList", email_cols: list) -> tuple[list, list]:
    """For each row: is any of its emails suppressed, and the first reason found."""
    flags = [False] * len(df)
    reasons: list = [None] * len(df)
    for col in email_cols:
        values = df[col]
        if isinstance(values, pd.DataFrame):  # repeated column name: take the first
            values = values.iloc[:, 0]
        for position, value in enumerate(values):
            if flags[position]:
                continue
            suppressed, reason = suppression_list.is_suppressed(value)
            if suppressed:
                flags[position] = True
                reasons[position] = reason
    return flags, reasons


class SuppressionList:
    """Manages bounce lists, opt-outs, and do-not-contact records."""

    def __init__(self):
        self.bounces: dict[str, dict] = {}  # email -> bounce info
        self.optouts: dict[str, dict] = {}  # email -> opt-out info
        self.complaints: dict[str, dict] = {}  # email -> complaint info

    def add_bounce(self, email: str, bounce_type: str = "hard", reason: str = None) -> bool:
        """Record a bounced email. Returns False when the email is blank (nothing is stored)."""
        email = _clean_email(email)
        if not email:
            return False
        self.bounces[email] = {
            "email": email,
            "bounce_type": bounce_type,  # hard, soft, block
            "reason": reason,
            "recorded_at": datetime.now().isoformat(),
            "bounce_count": self.bounces.get(email, {}).get("bounce_count", 0) + 1,
        }
        return True

    def add_optout(self, email: str, source: str = "manual", reason: str = None) -> bool:
        """Record an opt-out / unsubscribe. Returns False when the email is blank."""
        email = _clean_email(email)
        if not email:
            return False
        self.optouts[email] = {
            "email": email,
            "source": source,
            "reason": reason,
            "recorded_at": datetime.now().isoformat(),
        }
        return True

    def add_complaint(self, email: str, complaint_type: str = "spam") -> bool:
        """Record a spam complaint. Returns False when the email is blank."""
        email = _clean_email(email)
        if not email:
            return False
        self.complaints[email] = {
            "email": email,
            "complaint_type": complaint_type,
            "recorded_at": datetime.now().isoformat(),
        }
        return True

    def is_suppressed(self, email: str) -> tuple[bool, str | None]:
        """Check if an email is on any suppression list. A blank email never is."""
        email = _clean_email(email)
        if not email:
            return False, None
        if email in self.bounces:
            return True, f"bounced ({self.bounces[email]['bounce_type']})"
        if email in self.optouts:
            return True, f"opted out ({self.optouts[email]['source']})"
        if email in self.complaints:
            return True, f"complaint ({self.complaints[email]['complaint_type']})"
        return False, None

    def filter_suppressed(self, df: pd.DataFrame, email_col: str = "email") -> tuple[pd.DataFrame, dict]:
        """Filter out suppressed records from a DataFrame.

        ``email_col`` is used when the data has it. When it does not, every
        email column found in the data is checked ("work_email", "Email").
        With no email column at all nothing is removed and the report
        carries an "error".
        """
        df = df.copy()
        email_cols = _suppression_columns(df, email_col)
        sizes = {
            "bounce_list_size": len(self.bounces),
            "optout_list_size": len(self.optouts),
            "complaint_list_size": len(self.complaints),
        }
        if not email_cols:
            return df, {"suppressed": 0, "remaining": len(df), **sizes,
                        "email_columns_checked": [], "error": "No email column found"}

        flags, _ = _row_flags(df, self, email_cols)
        keep = np.array([not flag for flag in flags], dtype=bool)
        clean_df = df[keep]

        return clean_df, {
            "suppressed": len(df) - len(clean_df),
            "remaining": len(clean_df),
            **sizes,
            "email_columns_checked": [str(c) for c in email_cols],
        }

    def get_summary(self) -> dict:
        """Get suppression list summary.

        "total_suppressed" counts each email once, even when it is on more
        than one list. "total_entries" is the three list sizes added up.
        """
        everyone = set(self.bounces) | set(self.optouts) | set(self.complaints)
        return {
            "total_suppressed": len(everyone),
            "total_entries": len(self.bounces) + len(self.optouts) + len(self.complaints),
            "bounces": len(self.bounces),
            "hard_bounces": sum(1 for b in self.bounces.values() if b["bounce_type"] == "hard"),
            "soft_bounces": sum(1 for b in self.bounces.values() if b["bounce_type"] == "soft"),
            "optouts": len(self.optouts),
            "complaints": len(self.complaints),
        }

    def import_from_list(self, emails: list[str], list_type: str = "bounce") -> dict:
        """Bulk import emails to a suppression list.

        ``list_type`` is "bounce", "optout" or "complaint" (the plural forms
        work too). An unknown type imports nothing and returns an "error".
        Blank entries are skipped and counted.
        """
        kind = _list_type(list_type)
        if kind is None:
            return {"imported": 0, "skipped": len(emails or []), "list_type": list_type,
                    "error": f"Unknown list type {list_type!r}. Use bounce, optout or complaint"}

        imported = 0
        skipped = 0
        for email in emails or []:
            if kind == "bounce":
                added = self.add_bounce(email, "hard", "bulk import")
            elif kind == "optout":
                added = self.add_optout(email, "bulk import")
            else:
                added = self.add_complaint(email, "bulk import")
            imported += 1 if added else 0
            skipped += 0 if added else 1

        return {"imported": imported, "skipped": skipped, "list_type": kind}

    def export_list(self, list_type: str = "all") -> list[dict]:
        """Export suppression list entries.

        ``list_type`` is "all", or one list in either spelling ("bounce" or
        "bounces"). An unknown type gives an empty list.
        """
        if cols.text(list_type).lower() == "all":
            return (
                list(self.bounces.values())
                + list(self.optouts.values())
                + list(self.complaints.values())
            )
        kind = _list_type(list_type)
        if kind == "bounce":
            return list(self.bounces.values())
        elif kind == "optout":
            return list(self.optouts.values())
        elif kind == "complaint":
            return list(self.complaints.values())
        return []


def check_against_suppression(df: pd.DataFrame, suppression_list: SuppressionList, email_col: str = "email") -> pd.DataFrame:
    """Add suppression status columns to DataFrame.

    ``email_col`` is used when the data has it, otherwise every email column
    found in the data is checked. The columns checked are listed in
    ``df.attrs["suppression_columns"]``.
    """
    df = df.copy()
    email_cols = _suppression_columns(df, email_col)

    flags, reasons = _row_flags(df, suppression_list, email_cols)
    df["is_suppressed"] = flags
    df["suppression_reason"] = pd.Series(reasons, index=df.index, dtype=object)
    df.attrs["suppression_columns"] = [str(c) for c in email_cols]

    return df
