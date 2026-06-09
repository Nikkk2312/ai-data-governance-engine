"""AI email writer — generate personalized outreach from enriched data."""

from __future__ import annotations

from datetime import datetime


class AIEmailWriter:
    """Generates personalized sales emails from prospect data."""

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
                    "Following up — {value_prop_short}",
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
                    "Saw {company}'s {trigger_event} — thought of this",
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

I've reached out a few times and haven't heard back. No worries at all — I know timing is everything.

{brief_value_reminder}

If now's not the right time, I'll close out my notes. But if {pain_point} is still on your radar, just reply and I'm happy to help.

Best,
{sender_name}""",
                "tone": "respectful",
            },
        }

    def generate_email(self, prospect_data: dict, template_id: str = "cold_outreach",
                       sender_name: str = "Sales Rep", context: dict = None) -> dict:
        """Generate a personalized email for a prospect."""
        template = self.templates.get(template_id)
        if not template:
            return {"error": f"Template '{template_id}' not found"}

        context = context or {}

        # Extract prospect info
        first_name = prospect_data.get("first_name", prospect_data.get("name", "there").split()[0])
        company = prospect_data.get("company", "your company")
        title = prospect_data.get("title", prospect_data.get("job_title", ""))
        industry = prospect_data.get("industry", "")
        employees = prospect_data.get("employees", 0)

        # Generate personalization elements
        personalization = self._generate_personalization(prospect_data)
        value_prop = self._generate_value_prop(prospect_data, context)
        cta = self._generate_cta(prospect_data, template_id)
        social_proof = self._generate_social_proof(prospect_data)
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
            "follow_up_hook": context.get("follow_up_hook", "I know you're busy, so I'll keep this brief."),
            "trigger_event": context.get("trigger_event", "recent growth"),
            "trigger_relevance": context.get("trigger_relevance", "That often means new challenges."),
            "trigger_type": context.get("trigger_type", "news"),
            "referrer_name": context.get("referrer_name", "A colleague"),
            "topic": context.get("topic", "data quality"),
            "context": context.get("context", ""),
            "previous_subject": context.get("previous_subject", "our conversation"),
            "value_prop_short": value_prop.split(".")[0] if "." in value_prop else value_prop[:50],
            "brief_value_reminder": f"We help companies like {company} {pain_point.lower()}.",
        }

        # Generate subject
        import random
        subject_pattern = random.choice(template["subject_patterns"])
        subject = self._safe_format(subject_pattern, variables)

        # Generate body
        body = self._safe_format(template["body_template"], variables)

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
        }

        self.generated_emails.append(email)
        return email

    def generate_sequence(self, prospect_data: dict, sender_name: str = "Sales Rep",
                          steps: int = 5, context: dict = None) -> list[dict]:
        """Generate a multi-step email sequence."""
        context = context or {}
        sequence = []

        step_templates = ["cold_outreach", "follow_up", "trigger_based", "follow_up", "breakup"]

        for i in range(min(steps, len(step_templates))):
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
        hooks = []
        if data.get("tech_stack"):
            tech = data["tech_stack"] if isinstance(data["tech_stack"], str) else data["tech_stack"][0]
            hooks.append(f"{data.get('company', 'your team')} uses {tech}")
        if data.get("industry"):
            hooks.append(f"you're in the {data['industry']} space")
        if data.get("employees"):
            hooks.append(f"{data.get('company', 'your company')} is growing fast")
        if data.get("funding_stage"):
            hooks.append(f"congrats on the {data['funding_stage']} raise")

        return hooks[0] if hooks else f"{data.get('company', 'your team')} caught my attention"

    def _generate_value_prop(self, data: dict, context: dict) -> str:
        if context.get("value_proposition"):
            return context["value_proposition"]

        title = data.get("title", "").lower()
        if "sales" in title or "revenue" in title:
            return "We help sales teams spend less time on data research and more time selling. Our platform automates prospect research and enrichment."
        if "marketing" in title:
            return "We help marketing teams improve lead quality and database hygiene, so every campaign reaches the right people."
        if "ops" in title or "operations" in title:
            return "We help ops teams eliminate manual data cleanup and automate quality governance across all systems."
        return "We help teams improve data quality and automate prospect enrichment, saving hours of manual work."

    def _generate_cta(self, data: dict, template_id: str) -> str:
        if template_id == "breakup":
            return "Just reply 'yes' if you'd like to chat, or 'close' and I'll stop reaching out."
        seniority = self._infer_seniority(data.get("title", ""))
        if seniority in ["c_level", "vp"]:
            return "Would a 15-minute call next week make sense to explore this?"
        return "Open to a quick 15-minute chat this week? I can share some specific ideas for your team."

    def _generate_social_proof(self, data: dict) -> str:
        industry = data.get("industry", "").lower()
        if "technology" in industry or "software" in industry:
            return "Teams like yours at similar SaaS companies have seen 3x improvement in data accuracy."
        if "finance" in industry:
            return "Financial services teams using our platform reduced compliance risk by 40%."
        return "Companies like yours typically see results within the first week."

    def _infer_pain_point(self, data: dict) -> str:
        title = data.get("title", "").lower()
        if "sales" in title:
            return "improve pipeline data quality"
        if "marketing" in title:
            return "fix lead quality issues"
        if "ops" in title:
            return "automate data governance"
        return "improve data quality"

    def _infer_department(self, title: str) -> str:
        lower = title.lower()
        if "sales" in lower:
            return "sales"
        if "marketing" in lower:
            return "marketing"
        if "engineer" in lower:
            return "engineering"
        if "product" in lower:
            return "product"
        return "team"

    def _infer_seniority(self, title: str) -> str:
        lower = title.lower()
        if any(x in lower for x in ["chief", "ceo", "cfo", "cto", "president", "founder"]):
            return "c_level"
        if any(x in lower for x in ["vp", "vice president"]):
            return "vp"
        if "director" in lower:
            return "director"
        return "manager"

    def _score_personalization(self, data: dict) -> float:
        score = 0.0
        if data.get("company"):
            score += 0.2
        if data.get("title"):
            score += 0.2
        if data.get("industry"):
            score += 0.15
        if data.get("tech_stack"):
            score += 0.2
        if data.get("funding_stage"):
            score += 0.15
        if data.get("employees"):
            score += 0.1
        return round(min(score, 1.0), 2)

    def _safe_format(self, template: str, variables: dict) -> str:
        """Format template, ignoring missing keys."""
        try:
            return template.format(**variables)
        except KeyError:
            result = template
            for key, value in variables.items():
                result = result.replace("{" + key + "}", str(value))
            return result
