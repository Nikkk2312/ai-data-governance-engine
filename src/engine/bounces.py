"""Bounce and suppression list management — track bad emails and opt-outs."""

from __future__ import annotations

from datetime import datetime

import pandas as pd


class SuppressionList:
    """Manages bounce lists, opt-outs, and do-not-contact records."""

    def __init__(self):
        self.bounces: dict[str, dict] = {}  # email -> bounce info
        self.optouts: dict[str, dict] = {}  # email -> opt-out info
        self.complaints: dict[str, dict] = {}  # email -> complaint info

    def add_bounce(self, email: str, bounce_type: str = "hard", reason: str = None):
        """Record a bounced email."""
        email = email.strip().lower()
        self.bounces[email] = {
            "email": email,
            "bounce_type": bounce_type,  # hard, soft, block
            "reason": reason,
            "recorded_at": datetime.now().isoformat(),
            "bounce_count": self.bounces.get(email, {}).get("bounce_count", 0) + 1,
        }

    def add_optout(self, email: str, source: str = "manual", reason: str = None):
        """Record an opt-out / unsubscribe."""
        email = email.strip().lower()
        self.optouts[email] = {
            "email": email,
            "source": source,
            "reason": reason,
            "recorded_at": datetime.now().isoformat(),
        }

    def add_complaint(self, email: str, complaint_type: str = "spam"):
        """Record a spam complaint."""
        email = email.strip().lower()
        self.complaints[email] = {
            "email": email,
            "complaint_type": complaint_type,
            "recorded_at": datetime.now().isoformat(),
        }

    def is_suppressed(self, email: str) -> tuple[bool, str | None]:
        """Check if an email is on any suppression list."""
        email = email.strip().lower()
        if email in self.bounces:
            return True, f"bounced ({self.bounces[email]['bounce_type']})"
        if email in self.optouts:
            return True, f"opted out ({self.optouts[email]['source']})"
        if email in self.complaints:
            return True, f"complaint ({self.complaints[email]['complaint_type']})"
        return False, None

    def filter_suppressed(self, df: pd.DataFrame, email_col: str = "email") -> tuple[pd.DataFrame, dict]:
        """Filter out suppressed records from a DataFrame."""
        df = df.copy()
        if email_col not in df.columns:
            return df, {"suppressed": 0, "remaining": len(df)}

        df["_suppressed"] = False
        df["_suppression_reason"] = None

        for idx, row in df.iterrows():
            email = row.get(email_col)
            if pd.notna(email):
                suppressed, reason = self.is_suppressed(str(email))
                df.at[idx, "_suppressed"] = suppressed
                df.at[idx, "_suppression_reason"] = reason

        suppressed_count = df["_suppressed"].sum()
        clean_df = df[~df["_suppressed"]].drop(columns=["_suppressed", "_suppression_reason"])

        return clean_df, {
            "suppressed": int(suppressed_count),
            "remaining": len(clean_df),
            "bounce_list_size": len(self.bounces),
            "optout_list_size": len(self.optouts),
            "complaint_list_size": len(self.complaints),
        }

    def get_summary(self) -> dict:
        """Get suppression list summary."""
        return {
            "total_suppressed": len(self.bounces) + len(self.optouts) + len(self.complaints),
            "bounces": len(self.bounces),
            "hard_bounces": sum(1 for b in self.bounces.values() if b["bounce_type"] == "hard"),
            "soft_bounces": sum(1 for b in self.bounces.values() if b["bounce_type"] == "soft"),
            "optouts": len(self.optouts),
            "complaints": len(self.complaints),
        }

    def import_from_list(self, emails: list[str], list_type: str = "bounce"):
        """Bulk import emails to a suppression list."""
        for email in emails:
            if list_type == "bounce":
                self.add_bounce(email, "hard", "bulk import")
            elif list_type == "optout":
                self.add_optout(email, "bulk import")
            elif list_type == "complaint":
                self.add_complaint(email, "bulk import")

    def export_list(self, list_type: str = "all") -> list[dict]:
        """Export suppression list entries."""
        if list_type == "bounces":
            return list(self.bounces.values())
        elif list_type == "optouts":
            return list(self.optouts.values())
        elif list_type == "complaints":
            return list(self.complaints.values())
        else:
            return (
                list(self.bounces.values())
                + list(self.optouts.values())
                + list(self.complaints.values())
            )


def check_against_suppression(df: pd.DataFrame, suppression_list: SuppressionList, email_col: str = "email") -> pd.DataFrame:
    """Add suppression status columns to DataFrame."""
    df = df.copy()
    df["is_suppressed"] = False
    df["suppression_reason"] = None

    if email_col not in df.columns:
        return df

    for idx, row in df.iterrows():
        email = row.get(email_col)
        if pd.notna(email):
            suppressed, reason = suppression_list.is_suppressed(str(email))
            df.at[idx, "is_suppressed"] = suppressed
            df.at[idx, "suppression_reason"] = reason

    return df
