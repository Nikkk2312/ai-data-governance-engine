"""Bulk verification — single and batch email/phone verification."""

from __future__ import annotations

import re
from datetime import datetime

import pandas as pd


class BulkVerifier:
    """Provides single-transaction and bulk list verification."""

    def __init__(self):
        self.verification_results: list[dict] = []
        self.batch_jobs: dict[str, dict] = {}

    def verify_single(self, email: str = None, phone: str = None) -> dict:
        """Real-time single-transaction verification."""
        result = {"timestamp": datetime.now().isoformat()}

        if email:
            result["email"] = self._verify_email(email)

        if phone:
            result["phone"] = self._verify_phone(phone)

        self.verification_results.append(result)
        return result

    def verify_batch(self, emails: list[str] = None, phones: list[str] = None,
                     batch_id: str = None) -> dict:
        """Batch verification of email/phone lists."""
        batch_id = batch_id or f"batch_{datetime.now().strftime('%Y%m%d%H%M%S')}"

        results = {"batch_id": batch_id, "emails": [], "phones": [], "started_at": datetime.now().isoformat()}

        if emails:
            for email in emails:
                results["emails"].append(self._verify_email(email))

        if phones:
            for phone in phones:
                results["phones"].append(self._verify_phone(phone))

        # Summary stats
        if results["emails"]:
            valid_emails = sum(1 for e in results["emails"] if e["status"] == "valid")
            results["email_summary"] = {
                "total": len(results["emails"]),
                "valid": valid_emails,
                "invalid": len(results["emails"]) - valid_emails,
                "valid_pct": round(valid_emails / len(results["emails"]) * 100, 1),
            }

        if results["phones"]:
            valid_phones = sum(1 for p in results["phones"] if p["status"] == "valid")
            results["phone_summary"] = {
                "total": len(results["phones"]),
                "valid": valid_phones,
                "invalid": len(results["phones"]) - valid_phones,
                "valid_pct": round(valid_phones / len(results["phones"]) * 100, 1),
            }

        results["completed_at"] = datetime.now().isoformat()
        self.batch_jobs[batch_id] = results
        return results

    def verify_dataframe(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        """Verify all emails and phones in a DataFrame."""
        df = df.copy()

        email_col = None
        phone_col = None
        for col in df.columns:
            if "email" in col.lower() and not email_col:
                email_col = col
            if any(x in col.lower() for x in ["phone", "mobile"]) and not phone_col:
                phone_col = col

        stats = {"email_results": {}, "phone_results": {}}

        if email_col:
            email_results = df[email_col].apply(
                lambda x: self._verify_email(str(x)) if pd.notna(x) else self._verify_email("")
            )
            df["email_verification_status"] = email_results.apply(lambda x: x["status"])
            df["email_verification_reason"] = email_results.apply(lambda x: x.get("reason", ""))

            status_counts = df["email_verification_status"].value_counts().to_dict()
            stats["email_results"] = status_counts

        if phone_col:
            phone_results = df[phone_col].apply(
                lambda x: self._verify_phone(str(x)) if pd.notna(x) else self._verify_phone("")
            )
            df["phone_verification_status"] = phone_results.apply(lambda x: x["status"])

            status_counts = df["phone_verification_status"].value_counts().to_dict()
            stats["phone_results"] = status_counts

        stats["records_verified"] = len(df)
        return df, stats

    def get_batch_results(self, batch_id: str) -> dict:
        return self.batch_jobs.get(batch_id, {"error": "Batch not found"})

    def get_stats(self) -> dict:
        return {
            "total_verifications": len(self.verification_results),
            "batch_jobs": len(self.batch_jobs),
        }

    def _verify_email(self, email: str) -> dict:
        """Verify a single email address."""
        if not email or not email.strip():
            return {"email": email, "status": "invalid", "reason": "empty"}

        email = email.strip().lower()

        # Syntax check
        if not re.match(r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$', email):
            return {"email": email, "status": "invalid", "reason": "syntax_error"}

        local, domain = email.rsplit("@", 1)

        # Disposable domain check
        disposable = {"mailinator.com", "tempmail.com", "guerrillamail.com", "yopmail.com",
                      "throwaway.email", "10minutemail.com", "trashmail.com"}
        if domain in disposable:
            return {"email": email, "status": "risky", "reason": "disposable_domain"}

        # Role-based check
        role_prefixes = {"info", "admin", "support", "sales", "noreply", "no-reply",
                        "postmaster", "webmaster", "abuse"}
        prefix = local.split(".")[0] if "." in local else local
        if prefix in role_prefixes:
            return {"email": email, "status": "risky", "reason": "role_based"}

        # Valid
        return {"email": email, "status": "valid", "reason": "passed_all_checks"}

    def _verify_phone(self, phone: str) -> dict:
        """Verify a single phone number."""
        if not phone or not phone.strip():
            return {"phone": phone, "status": "invalid", "reason": "empty"}

        digits = re.sub(r'[^\d]', '', phone)

        if len(digits) < 7:
            return {"phone": phone, "status": "invalid", "reason": "too_short"}
        if len(digits) > 15:
            return {"phone": phone, "status": "invalid", "reason": "too_long"}

        return {"phone": phone, "status": "valid", "digits": len(digits)}
