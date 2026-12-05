"""Form helpers: syntax checks on a submission, shorter forms, abandoned capture.

The checks are syntax only: one email pattern, a short list of disposable
domains and a digit count for phones. Nothing is sent to a mail server and no
number is dialled, so "valid" here means "well formed", not "reachable".
"""

from __future__ import annotations

import math
import re
from datetime import datetime

from engine.columns import is_filled, text
from engine.title_standardization import classify_title, has_keyword

DISPOSABLE_DOMAINS = {"mailinator.com", "tempmail.com", "guerrillamail.com", "yopmail.com"}
FREE_DOMAINS = {"gmail.com", "yahoo.com", "hotmail.com", "outlook.com", "aol.com"}


def _phone_digits(value) -> str:
    """Digits of a phone value. A number read as a float ("4155550101.0") loses the ".0"."""
    raw = text(value)
    if re.fullmatch(r"\d+\.0", raw):
        raw = raw[:-2]
    return re.sub(r"[^\d]", "", raw)


def _to_number(value) -> float | None:
    """Read a count such as 250, 250.0 or "1,200". Missing or unreadable gives None."""
    if not is_filled(value) or isinstance(value, bool):
        return None
    try:
        number = float(str(value).replace(",", "").strip())
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


class FormIntelligence:
    """Handles form-related features: syntax checks, shortening, abandoned capture."""

    def __init__(self):
        self.form_submissions: list[dict] = []
        self.abandoned_forms: list[dict] = []
        self.verified_submissions: list[dict] = []
        self.form_configs: dict[str, dict] = {}

    def verify_submission(self, data: dict) -> dict:
        """Check a form submission for well-formed values and required fields.

        Syntax only: the email must look like an address and not use a known
        disposable domain, the phone must have at least 7 digits, and email,
        first_name and last_name must be filled. Missing (None) values are
        treated as blank, never as text.
        """
        data = data or {}
        results = {}
        issues = []

        # Email check
        email = text(data.get("email"))
        if email:
            email_valid = bool(re.match(r'^[^@\s]+@[^@\s]+\.[^@\s]+$', email))
            results["email_valid"] = email_valid
            if not email_valid:
                issues.append("invalid_email")

            # Check disposable (domains compare in lower case)
            domain = email.rsplit("@", 1)[1].lower() if "@" in email else ""
            if domain in DISPOSABLE_DOMAINS:
                results["email_disposable"] = True
                issues.append("disposable_email")

        # Phone check
        if is_filled(data.get("phone")):
            digits = _phone_digits(data.get("phone"))
            results["phone_valid"] = len(digits) >= 7
            if len(digits) < 7:
                issues.append("invalid_phone")

        # Required fields check
        required = ["email", "first_name", "last_name"]
        for field in required:
            if not text(data.get(field)):
                issues.append(f"missing_{field}")

        submission = {
            "data": data,
            "verification": results,
            "issues": issues,
            "is_valid": len(issues) == 0,
            "checks": "syntax_only",
            "timestamp": datetime.now().isoformat(),
        }

        if submission["is_valid"]:
            self.verified_submissions.append(submission)
        self.form_submissions.append(submission)

        return submission

    def capture_abandoned(self, partial_data: dict, form_id: str = "default",
                          fields_completed: list[str] = None) -> dict:
        """Capture partially completed form data."""
        partial_data = partial_data or {}
        entry = {
            "form_id": form_id,
            "partial_data": partial_data,
            "fields_completed": fields_completed or list(partial_data.keys()),
            "fields_count": len(partial_data),
            "has_email": bool(text(partial_data.get("email"))),
            "timestamp": datetime.now().isoformat(),
        }
        self.abandoned_forms.append(entry)
        return entry

    def get_form_shortening_config(self, known_fields: dict) -> dict:
        """Given known data, suggest which form fields can be hidden/pre-filled."""
        known_fields = known_fields or {}
        can_hide = []
        can_prefill = []

        all_fields = ["email", "first_name", "last_name", "company", "phone",
                      "job_title", "industry", "country", "city", "state"]

        for field in all_fields:
            if is_filled(known_fields.get(field)):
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
        """Score an inbound lead from form submission (additive rules, 0 to 100)."""
        submission = submission or {}
        score = 0.0
        factors = []

        # Business email bonus
        email = text(submission.get("email"))
        if email and "@" in email:
            domain = email.rsplit("@", 1)[1].lower()
            if domain not in FREE_DOMAINS:
                score += 20
                factors.append("business_email")
            else:
                score += 5
                factors.append("personal_email")

        # Title-based scoring, on whole words ("Instructor" holds no "cto")
        title = text(submission.get("job_title")) or text(submission.get("title"))
        seniority = classify_title(title).get("seniority")
        if seniority in ("c_level", "vp", "director"):
            score += 30
            factors.append("senior_title")
        elif seniority == "manager" or has_keyword(title, ["manager", "lead"]):
            score += 15
            factors.append("mid_title")

        # Company size
        emp = _to_number(submission.get("employees"))
        if emp is None:
            emp = _to_number(submission.get("company_size"))
        if emp is not None:
            if emp > 1000:
                score += 20
                factors.append("enterprise")
            elif emp > 100:
                score += 15
                factors.append("mid_market")
            elif emp > 10:
                score += 10
                factors.append("smb")

        # Completeness bonus
        filled = sum(1 for v in submission.values() if is_filled(v))
        if filled >= 8:
            score += 10
            factors.append("high_completeness")

        # Phone provided
        if is_filled(submission.get("phone")):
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
