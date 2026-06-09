"""Form intelligence — real-time verification, shortening, abandoned capture."""

from __future__ import annotations

import re
from datetime import datetime
from collections import defaultdict


class FormIntelligence:
    """Handles form-related features: verification, shortening, abandoned capture."""

    def __init__(self):
        self.form_submissions: list[dict] = []
        self.abandoned_forms: list[dict] = []
        self.verified_submissions: list[dict] = []
        self.form_configs: dict[str, dict] = {}

    def verify_submission(self, data: dict) -> dict:
        """Real-time verification of form submission data."""
        results = {}
        issues = []

        # Email verification
        email = data.get("email", "")
        if email:
            email_valid = bool(re.match(r'^[^@]+@[^@]+\.[^@]+$', email))
            results["email_valid"] = email_valid
            if not email_valid:
                issues.append("invalid_email")

            # Check disposable
            domain = email.split("@")[1] if "@" in email else ""
            disposable_domains = {"mailinator.com", "tempmail.com", "guerrillamail.com", "yopmail.com"}
            if domain in disposable_domains:
                results["email_disposable"] = True
                issues.append("disposable_email")

        # Phone verification
        phone = data.get("phone", "")
        if phone:
            digits = re.sub(r'[^\d]', '', phone)
            results["phone_valid"] = len(digits) >= 7
            if len(digits) < 7:
                issues.append("invalid_phone")

        # Required fields check
        required = ["email", "first_name", "last_name"]
        for field in required:
            if not data.get(field, "").strip():
                issues.append(f"missing_{field}")

        submission = {
            "data": data,
            "verification": results,
            "issues": issues,
            "is_valid": len(issues) == 0,
            "timestamp": datetime.now().isoformat(),
        }

        if submission["is_valid"]:
            self.verified_submissions.append(submission)
        self.form_submissions.append(submission)

        return submission

    def capture_abandoned(self, partial_data: dict, form_id: str = "default",
                          fields_completed: list[str] = None) -> dict:
        """Capture partially completed form data."""
        entry = {
            "form_id": form_id,
            "partial_data": partial_data,
            "fields_completed": fields_completed or list(partial_data.keys()),
            "fields_count": len(partial_data),
            "has_email": bool(partial_data.get("email")),
            "timestamp": datetime.now().isoformat(),
        }
        self.abandoned_forms.append(entry)
        return entry

    def get_form_shortening_config(self, known_fields: dict) -> dict:
        """Given known data, suggest which form fields can be hidden/pre-filled."""
        can_hide = []
        can_prefill = []

        all_fields = ["email", "first_name", "last_name", "company", "phone",
                      "job_title", "industry", "country", "city", "state"]

        for field in all_fields:
            if field in known_fields and known_fields[field]:
                can_prefill.append({"field": field, "value": known_fields[field]})
                can_hide.append(field)

        visible_fields = [f for f in all_fields if f not in can_hide]

        return {
            "total_fields": len(all_fields),
            "can_hide": len(can_hide),
            "visible_fields": visible_fields,
            "prefill_data": can_prefill,
            "reduction_pct": round(len(can_hide) / len(all_fields) * 100, 1),
        }

    def score_inbound_lead(self, submission: dict) -> dict:
        """Score an inbound lead from form submission."""
        score = 0.0
        factors = []

        # Business email bonus
        email = submission.get("email", "")
        if email and "@" in email:
            domain = email.split("@")[1]
            free_domains = {"gmail.com", "yahoo.com", "hotmail.com", "outlook.com", "aol.com"}
            if domain not in free_domains:
                score += 20
                factors.append("business_email")
            else:
                score += 5
                factors.append("personal_email")

        # Title-based scoring
        title = submission.get("job_title", submission.get("title", "")).lower()
        if any(x in title for x in ["vp", "vice president", "director", "head", "chief", "cto", "cmo"]):
            score += 30
            factors.append("senior_title")
        elif any(x in title for x in ["manager", "lead"]):
            score += 15
            factors.append("mid_title")

        # Company size
        employees = submission.get("employees", submission.get("company_size", 0))
        try:
            emp = int(employees)
            if emp > 1000:
                score += 20
                factors.append("enterprise")
            elif emp > 100:
                score += 15
                factors.append("mid_market")
            elif emp > 10:
                score += 10
                factors.append("smb")
        except (ValueError, TypeError):
            pass

        # Completeness bonus
        filled = sum(1 for v in submission.values() if v and str(v).strip())
        if filled >= 8:
            score += 10
            factors.append("high_completeness")

        # Phone provided
        if submission.get("phone"):
            score += 5
            factors.append("phone_provided")

        tier = "A" if score >= 60 else "B" if score >= 40 else "C" if score >= 20 else "D"

        return {
            "score": round(min(score, 100), 1),
            "tier": tier,
            "factors": factors,
            "recommended_action": self._recommend_action(tier),
        }

    def get_abandoned_forms(self, limit: int = 50) -> list[dict]:
        return self.abandoned_forms[-limit:]

    def get_stats(self) -> dict:
        return {
            "total_submissions": len(self.form_submissions),
            "valid_submissions": len(self.verified_submissions),
            "abandoned_forms": len(self.abandoned_forms),
            "validation_rate": round(
                len(self.verified_submissions) / max(len(self.form_submissions), 1) * 100, 1
            ),
            "abandonment_with_email": sum(1 for a in self.abandoned_forms if a["has_email"]),
        }

    def _recommend_action(self, tier: str) -> str:
        if tier == "A":
            return "immediate_call"
        elif tier == "B":
            return "priority_email"
        elif tier == "C":
            return "nurture_sequence"
        return "marketing_drip"
