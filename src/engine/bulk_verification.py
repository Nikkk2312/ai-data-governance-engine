"""Bulk verification: format checks for single values and lists of emails and phones.

What is checked: email syntax, a short list of disposable domains, a short
list of role prefixes, and the digit count of a phone number. Nothing else.
No DNS lookup is made, no mail server is asked and no phone network is
contacted, so "valid" here means "well formed", not "this mailbox exists".
"""

from __future__ import annotations

import re
import uuid
from datetime import datetime

import pandas as pd

from engine import columns as cols

CHECK_NOTE = (
    "Format checks only: syntax, a disposable domain list and role prefixes. "
    "No DNS lookup or mailbox check is made."
)
PHONE_NOTE = "Digit count only (7 to 15 digits). The number is not dialled or looked up."

EMAIL_CHECKS = ["syntax", "disposable_domain_list", "role_prefix"]

_LOCAL_PART = re.compile(r"^[a-z0-9_%+\-]+(\.[a-z0-9_%+\-]+)*$")
_DOMAIN_LABEL = re.compile(r"^[a-z0-9]([a-z0-9\-]*[a-z0-9])?$")

DISPOSABLE_DOMAINS = {"mailinator.com", "tempmail.com", "guerrillamail.com", "yopmail.com",
                      "throwaway.email", "10minutemail.com", "trashmail.com"}
ROLE_PREFIXES = {"info", "admin", "support", "sales", "noreply", "no-reply",
                 "postmaster", "webmaster", "abuse"}


def _syntax_ok(email: str) -> bool:
    """True for a well formed address.

    The local part may not start or end with a dot or hold two dots in a
    row. The domain needs at least two labels, no empty label, and a last
    label of two or more letters.
    """
    if email.count("@") != 1:
        return False
    local, domain = email.split("@")
    if not local or len(local) > 64 or len(domain) > 253:
        return False
    if not _LOCAL_PART.match(local):
        return False
    labels = domain.split(".")
    if len(labels) < 2 or not all(_DOMAIN_LABEL.match(label) for label in labels):
        return False
    return len(labels[-1]) >= 2 and labels[-1].isalpha()


def _summary(results: list[dict]) -> dict:
    total = len(results)
    valid = sum(1 for r in results if r["status"] == "valid")
    risky = sum(1 for r in results if r["status"] == "risky")
    return {
        "total": total,
        "valid": valid,
        "risky": risky,
        "invalid": total - valid - risky,
        "valid_pct": round(valid / total * 100, 1),
    }


class BulkVerifier:
    """Format checks for one value or a whole list (no network use)."""

    def __init__(self):
        self.verification_results: list[dict] = []
        self.batch_jobs: dict[str, dict] = {}

    def verify_single(self, email: str = None, phone: str = None) -> dict:
        """Check one email and/or one phone number. Format checks only."""
        result = {"timestamp": datetime.now().isoformat()}

        if email:
            result["email"] = self._verify_email(email)

        if phone:
            result["phone"] = self._verify_phone(phone)

        self.verification_results.append(result)
        return result

    def verify_batch(self, emails: list[str] = None, phones: list[str] = None,
                     batch_id: str = None) -> dict:
        """Batch check of email/phone lists. Format checks only.

        In the summaries "risky" (disposable or role address) is counted on
        its own and is not part of "invalid".
        """
        batch_id = batch_id or f"batch_{uuid.uuid4().hex[:12]}"

        results = {"batch_id": batch_id, "emails": [], "phones": [], "started_at": datetime.now().isoformat()}

        if emails:
            for email in emails:
                results["emails"].append(self._verify_email(email))

        if phones:
            for phone in phones:
                results["phones"].append(self._verify_phone(phone))

        # Summary stats
        if results["emails"]:
            results["email_summary"] = _summary(results["emails"])

        if results["phones"]:
            results["phone_summary"] = _summary(results["phones"])

        results["note"] = CHECK_NOTE
        results["completed_at"] = datetime.now().isoformat()
        self.batch_jobs[batch_id] = results
        return results

    def verify_dataframe(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        """Check the main email column and the first phone column of a DataFrame."""
        df = df.copy()

        email_col = cols.primary_email_column(df)
        phone_found = cols.phone_columns(df)
        phone_col = phone_found[0] if phone_found else None

        stats = {"email_results": {}, "phone_results": {}}

        if email_col:
            email_results = [self._verify_email(value) for value in df[email_col]]
            df["email_verification_status"] = [r["status"] for r in email_results]
            df["email_verification_reason"] = [r.get("reason", "") for r in email_results]

            stats["email_results"] = {
                str(k): int(v) for k, v in df["email_verification_status"].value_counts().items()
            }
            stats["email_column"] = str(email_col)

        if phone_col:
            phone_results = [self._verify_phone(value) for value in df[phone_col]]
            df["phone_verification_status"] = [r["status"] for r in phone_results]

            stats["phone_results"] = {
                str(k): int(v) for k, v in df["phone_verification_status"].value_counts().items()
            }
            stats["phone_column"] = str(phone_col)

        stats["records_verified"] = len(df)
        stats["note"] = CHECK_NOTE
        return df, stats

    def get_batch_results(self, batch_id: str) -> dict:
        return self.batch_jobs.get(batch_id, {"error": "Batch not found"})

    def get_stats(self) -> dict:
        return {
            "total_verifications": len(self.verification_results),
            "batch_jobs": len(self.batch_jobs),
        }

    def _verify_email(self, email: str) -> dict:
        """Check the format of a single email address (no DNS, no mailbox check)."""
        cleaned = cols.text(email).lower()
        if not cleaned:
            return {"email": email if isinstance(email, str) else None, "status": "invalid", "reason": "empty"}

        email = cleaned

        # Syntax check
        if not _syntax_ok(email):
            return {"email": email, "status": "invalid", "reason": "syntax_error"}

        local, domain = email.rsplit("@", 1)

        # Disposable domain check
        if domain in DISPOSABLE_DOMAINS:
            return {"email": email, "status": "risky", "reason": "disposable_domain"}

        # Role-based check
        prefix = local.split(".")[0] if "." in local else local
        if prefix in ROLE_PREFIXES:
            return {"email": email, "status": "risky", "reason": "role_based"}

        # Well formed. Whether the mailbox exists was not checked.
        return {"email": email, "status": "valid", "reason": "syntax_ok",
                "checks": list(EMAIL_CHECKS), "mailbox_checked": False}

    def _verify_phone(self, phone: str) -> dict:
        """Check the digit count of a single phone number (7 to 15 digits)."""
        shown = cols.text(phone)
        if not shown:
            return {"phone": phone if isinstance(phone, str) else None, "status": "invalid", "reason": "empty"}

        # A number read from a spreadsheet as a float ends in ".0"
        shown = re.sub(r"\.0+$", "", shown) if re.fullmatch(r"\d+\.0+", shown) else shown
        digits = re.sub(r'[^\d]', '', shown)

        if len(digits) < 7:
            return {"phone": shown, "status": "invalid", "reason": "too_short"}
        if len(digits) > 15:
            return {"phone": shown, "status": "invalid", "reason": "too_long"}

        return {"phone": shown, "status": "valid", "reason": "length_ok", "digits": len(digits)}
