"""Outreach email drafts filled from fixed templates and the prospect's data.

Despite the module name, no language model is called. A draft is one of five
fixed templates with the prospect's fields dropped in. No statistic, customer
result or growth claim is made up: proof text is only used when the caller
passes it in ``context["social_proof"]``. Every draft is marked
``"simulated": True`` and lists the placeholders it had to fall back on.
"""

from __future__ import annotations

import math
import random
import re
from datetime import datetime

import pandas as pd

from engine.title_standardization import classify_title, has_keyword

EMAIL_NOTE = "Filled from a fixed template. No language model is called and no claim is researched."

# Context values a template may need, with the fallback used when the caller gives none.
_CONTEXT_DEFAULTS = {
    "follow_up_hook": "I know you're busy, so I'll keep this brief.",
    "trigger_event": "your recent news",
    "trigger_relevance": "That often means new challenges.",
    "trigger_type": "news",
    "referrer_name": "A colleague",
    "topic": "data quality",
    "context": "",
    "previous_subject": "our conversation",
}


def _filled(value) -> bool:
    """True when a value holds something: not None, not NaN, not blank, not an empty list."""
    if value is None:
        return False
    if isinstance(value, (list, tuple, set, dict)):
        return len(value) > 0
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        pass
    return str(value).strip() != ""


def _text(value) -> str:
    """The value as stripped text, or "" when it is not filled."""
    if isinstance(value, (list, tuple, set, dict)):
        return ""
    return str(value).strip() if _filled(value) else ""


def _title_of(data: dict) -> str:
    return _text(data.get("title")) or _text(data.get("job_title"))


class AIEmailWriter:
    """Fills fixed email templates with prospect data (no model call)."""

    def __init__(self):
        self.templates: dict[str, dict] = {}
        self.generated_emails: list[dict] = []
        self._init_default_templates()

    def _init_default_templates(self):
        self.templates = {
            "cold_outreach": {
                "name": "Cold Outreach",
                "subject_patterns": [
                    "Quick question about {company}'s {department}",
                    "{first_name}, thought of {company} when I saw this",
                    "Idea for {company}'s {pain_point}",
                ],
                "body_template": """Hi {first_name},

I noticed {personalization_hook}.

{value_proposition}

{social_proof}

{call_to_action}

Best,
{sender_name}""",
                "tone": "professional",
            },
            "follow_up": {
                "name": "Follow Up",
                "subject_patterns": [
                    "Re: {previous_subject}",
                    "Following up: {value_prop_short}",
                    "{first_name}, quick follow-up",
                ],
                "body_template": """Hi {first_name},

I wanted to circle back on my previous message. {follow_up_hook}

{brief_value_prop}

{call_to_action}

Best,
{sender_name}""",
                "tone": "casual",
            },
            "trigger_based": {
                "name": "Signal/Trigger Based",
                "subject_patterns": [
                    "Congrats on {trigger_event}!",
                    "Saw {company}'s {trigger_event}, thought of this",
                    "Re: {company}'s recent {trigger_type}",
                ],
                "body_template": """Hi {first_name},

Congrats on {trigger_event}! {trigger_relevance}

{value_proposition}

{call_to_action}

Best,
{sender_name}""",
                "tone": "enthusiastic",
            },
            "referral": {
                "name": "Referral/Warm Intro",
                "subject_patterns": [
                    "{referrer_name} suggested I reach out",
                    "Introduction via {referrer_name}",
                ],
                "body_template": """Hi {first_name},

{referrer_name} suggested I connect with you about {topic}.

{context}

{call_to_action}

Best,
{sender_name}""",
                "tone": "warm",
            },
            "breakup": {
                "name": "Breakup Email",
                "subject_patterns": [
                    "Should I close your file?",
                    "One last thing, {first_name}",
                    "Closing the loop",
                ],
                "body_template": """Hi {first_name},

I've reached out a few times and haven't heard back. No worries at all, I know timing is everything.

{brief_value_reminder}

If now's not the right time, I'll close out my notes. But if {pain_point} is still on your radar, just reply and I'm happy to help.

Best,
{sender_name}""",
                "tone": "respectful",
            },
        }

    def generate_email(self, prospect_data: dict, template_id: str = "cold_outreach",
                       sender_name: str = "Sales Rep", context: dict = None) -> dict:
        """Fill a template for one prospect.

        Missing or blank prospect fields fall back to neutral words ("there",
        "your company"). The result lists every fallback in
        ``placeholders_used`` so a reader can see what was not real data.
        """
        template = self.templates.get(template_id)
        if not template:
            return {"error": f"Template '{template_id}' not found"}

        prospect_data = prospect_data or {}
        context = context or {}
        placeholders = []

        # Extract prospect info
        first_name = _text(prospect_data.get("first_name"))
        if not first_name:
            full_name = _text(prospect_data.get("name"))
            first_name = full_name.split()[0] if full_name else "there"
            if not full_name:
                placeholders.append("first_name")
        company = _text(prospect_data.get("company"))
        if not company:
            company = "your company"
            placeholders.append("company")
        title = _title_of(prospect_data)
        industry = _text(prospect_data.get("industry"))

        # Generate personalization elements
        personalization = self._generate_personalization(prospect_data)
        value_prop = self._generate_value_prop(prospect_data, context)
        cta = self._generate_cta(prospect_data, template_id)
        social_proof = self._generate_social_proof(prospect_data, context)
        pain_point = self._infer_pain_point(prospect_data)

        # Build variables
        variables = {
            "first_name": first_name,
            "company": company,
            "title": title,
            "industry": industry,
            "department": self._infer_department(title),
            "pain_point": pain_point,
            "personalization_hook": personalization,
            "value_proposition": value_prop,
            "social_proof": social_proof,
            "call_to_action": cta,
            "sender_name": sender_name,
            "brief_value_prop": value_prop.split(".")[0] + "." if "." in value_prop else value_prop,
            "value_prop_short": value_prop.split(".")[0] if "." in value_prop else value_prop[:50],
            "brief_value_reminder": f"We help companies like {company} {pain_point.lower()}.",
        }
        for key, fallback in _CONTEXT_DEFAULTS.items():
            given = _text(context.get(key))
            variables[key] = given or fallback

        # Generate subject
        subject_pattern = random.choice(template["subject_patterns"])
        subject = self._safe_format(subject_pattern, variables)

        # Generate body. An empty paragraph (no proof text given) is dropped.
        body = self._safe_format(template["body_template"], variables)
        body = re.sub(r"\n[ \t]*\n(?:[ \t]*\n)+", "\n\n", body)

        used_text = subject_pattern + template["body_template"]
        for key, fallback in _CONTEXT_DEFAULTS.items():
            if fallback and not _text(context.get(key)) and "{" + key + "}" in used_text:
                placeholders.append(key)

        email = {
            "id": f"email_{datetime.now().strftime('%Y%m%d%H%M%S')}_{len(self.generated_emails)}",
            "template": template_id,
            "subject": subject,
            "body": body,
            "prospect": first_name,
            "company": company,
            "tone": template["tone"],
            "personalization_score": self._score_personalization(prospect_data),
            "generated_at": datetime.now().isoformat(),
            "simulated": True,
            "note": EMAIL_NOTE,
            "placeholders_used": placeholders,
        }

        self.generated_emails.append(email)
        return email

    def generate_sequence(self, prospect_data: dict, sender_name: str = "Sales Rep",
                          steps: int = 5, context: dict = None) -> list[dict]:
        """Fill a fixed run of templates (up to five steps) for one prospect."""
        context = context or {}
        sequence = []

        step_templates = ["cold_outreach", "follow_up", "trigger_based", "follow_up", "breakup"]
        try:
            steps = int(steps)
        except (TypeError, ValueError):
            steps = len(step_templates)

        for i in range(max(0, min(steps, len(step_templates)))):
            template_id = step_templates[i]
            step_context = {**context, "step": i + 1}

            if i > 0:
                step_context["previous_subject"] = sequence[0]["subject"] if sequence else ""

            email = self.generate_email(prospect_data, template_id, sender_name, step_context)
            email["sequence_step"] = i + 1
            email["suggested_delay_days"] = [0, 3, 7, 14, 21][i]
            sequence.append(email)

        return sequence

    def add_template(self, template_id: str, name: str, subject_patterns: list[str],
                     body_template: str, tone: str = "professional") -> dict:
        """Add a custom email template."""
        self.templates[template_id] = {
            "name": name,
            "subject_patterns": subject_patterns,
            "body_template": body_template,
            "tone": tone,
        }
        return {"template_id": template_id, "status": "created"}

    def list_templates(self) -> list[dict]:
        return [
            {"id": tid, "name": t["name"], "tone": t["tone"]}
            for tid, t in self.templates.items()
        ]

    def get_stats(self) -> dict:
        return {
            "total_generated": len(self.generated_emails),
            "templates_available": len(self.templates),
            "avg_personalization_score": round(
                sum(e.get("personalization_score", 0) for e in self.generated_emails)
                / max(len(self.generated_emails), 1), 2
            ),
        }

    def _generate_personalization(self, data: dict) -> str:
        """One opening hook, built only from facts in the prospect data."""
        company = _text(data.get("company"))
        hooks = []

        tech = data.get("tech_stack")
        if isinstance(tech, (list, tuple)):
            tech = next((t for t in tech if _filled(t)), None)
        tech = _text(tech).split(",")[0].strip()
        if tech:
            hooks.append(f"{company or 'your team'} uses {tech}")
        if _filled(data.get("industry")):
            hooks.append(f"you're in the {_text(data.get('industry'))} space")
        employees = self._employee_count(data)
        if employees:
            hooks.append(f"{company or 'your company'} has about {employees:,} employees")
        if _filled(data.get("funding_stage")):
            hooks.append(f"{company or 'your company'} is at the {_text(data.get('funding_stage'))} stage")

        return hooks[0] if hooks else f"{company or 'your team'} caught my attention"

    def _employee_count(self, data: dict) -> int | None:
        raw = data.get("employees")
        if not _filled(raw) or isinstance(raw, bool):
            return None
        try:
            count = float(str(raw).replace(",", ""))
        except (TypeError, ValueError):
            return None
        return int(count) if math.isfinite(count) and count > 0 else None

    def _generate_value_prop(self, data: dict, context: dict) -> str:
        if _filled(context.get("value_proposition")):
            return _text(context.get("value_proposition"))

        title = _title_of(data).lower()
        if has_keyword(title, ["sales", "revenue"]):
            return "We help sales teams spend less time on data research and more time selling. Our platform automates prospect research and enrichment."
        if has_keyword(title, ["marketing"]):
            return "We help marketing teams improve lead quality and database hygiene, so every campaign reaches the right people."
        if has_keyword(title, ["ops", "operations", "revops"]):
            return "We help ops teams eliminate manual data cleanup and automate quality governance across all systems."
        return "We help teams improve data quality and automate prospect enrichment, saving hours of manual work."

    def _generate_cta(self, data: dict, template_id: str) -> str:
        if template_id == "breakup":
            return "Just reply 'yes' if you'd like to chat, or 'close' and I'll stop reaching out."
        seniority = self._infer_seniority(_title_of(data))
        if seniority in ["c_level", "vp"]:
            return "Would a 15-minute call next week make sense to explore this?"
        return "Open to a quick 15-minute chat this week? I can share some specific ideas for your team."

    def _generate_social_proof(self, data: dict, context: dict = None) -> str:
        """Proof text supplied by the caller in ``context["social_proof"]``, else nothing.

        This module holds no customer results, so it never writes any.
        """
        return _text((context or {}).get("social_proof"))

    def _infer_pain_point(self, data: dict) -> str:
        title = _title_of(data).lower()
        if has_keyword(title, ["sales"]):
            return "improve pipeline data quality"
        if has_keyword(title, ["marketing"]):
            return "fix lead quality issues"
        if has_keyword(title, ["ops", "operations", "revops"]):
            return "automate data governance"
        return "improve data quality"

    def _infer_department(self, title: str) -> str:
        lower = _text(title).lower()
        if has_keyword(lower, ["sales"]):
            return "sales"
        if has_keyword(lower, ["marketing"]):
            return "marketing"
        if has_keyword(lower, ["engineer", "engineering", "engineers"]):
            return "engineering"
        if has_keyword(lower, ["product"]):
            return "product"
        return "team"

    def _infer_seniority(self, title: str) -> str:
        """c_level, vp or director from the title (whole words). Anything else is "manager"."""
        level = classify_title(_text(title)).get("seniority")
        return level if level in ("c_level", "vp", "director") else "manager"

    def _score_personalization(self, data: dict) -> float:
        """Share of the personalization inputs that are filled (0 to 1)."""
        score = 0.0
        if _filled(data.get("company")):
            score += 0.2
        if _title_of(data):
            score += 0.2
        if _filled(data.get("industry")):
            score += 0.15
        if _filled(data.get("tech_stack")):
            score += 0.2
        if _filled(data.get("funding_stage")):
            score += 0.15
        if self._employee_count(data):
            score += 0.1
        return round(min(score, 1.0), 2)

    def _safe_format(self, template: str, variables: dict) -> str:
        """Format template, leaving unknown or malformed placeholders as they are."""
        try:
            return template.format(**variables)
        except (KeyError, ValueError, IndexError):
            result = template
            for key, value in variables.items():
                result = result.replace("{" + key + "}", str(value))
            return result
