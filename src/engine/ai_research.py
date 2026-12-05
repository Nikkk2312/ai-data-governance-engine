"""Research briefs built from the data passed in. No outside research is done.

Despite the module name, nothing here calls a model or looks anything up. A
brief re-labels the fields it is given and adds rule-based guesses (seniority,
department, likely responsibilities, a suggested approach). Every brief is
marked ``"simulated": True`` and carries a short note saying so.
"""

from __future__ import annotations

import math
import uuid
from datetime import datetime

import pandas as pd

from engine.title_standardization import classify_title, has_keyword

BRIEF_NOTE = (
    "Built only from the fields passed in. No outside research is done. "
    "Seniority, department, responsibilities, pain points and the suggested "
    "approach are rule-based guesses from the job title and company size."
)


def _filled(value) -> bool:
    """True when a value holds something: not None, not NaN, not blank, not an empty list."""
    if value is None:
        return False
    if isinstance(value, (list, tuple, set, dict)):
        return len(value) > 0
    if isinstance(value, float) and math.isnan(value):
        return False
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


def _clean(value):
    """A value safe to put in a brief: missing becomes None, numpy numbers become plain."""
    if not _filled(value):
        return [] if isinstance(value, (list, tuple, set)) else None
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        try:
            return value.item()
        except (AttributeError, ValueError):
            return value
    return value


def _number(value) -> float | None:
    """Read a count or an amount. "1,200" and 1200.0 both give 1200.0. Missing gives None."""
    if not _filled(value) or isinstance(value, (list, tuple, set, dict, bool)):
        return None
    try:
        number = float(str(value).replace(",", "").replace("$", "").strip())
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _first(data: dict, *keys):
    """The first filled value among the keys, or None."""
    for key in keys:
        if _filled(data.get(key)):
            return data.get(key)
    return None


def _tech_list(tech_stack) -> list[str]:
    """Technology names as a list. Accepts a list or text split on commas and semicolons."""
    if not _filled(tech_stack):
        return []
    if isinstance(tech_stack, (list, tuple, set)):
        items = list(tech_stack)
    else:
        items = str(tech_stack).replace(";", ",").replace("|", ",").split(",")
    return [str(t).strip() for t in items if _filled(t)]


class AIResearchAgent:
    """Builds briefs from the data it is given (rule based, no external call)."""

    def __init__(self):
        self.briefs: dict[str, dict] = {}
        self.templates = {
            "company_brief": {
                "sections": [
                    "company_overview",
                    "key_metrics",
                    "technology_stack",
                    "recent_signals",
                    "competitive_landscape",
                    "recommended_approach",
                ],
            },
            "contact_brief": {
                "sections": [
                    "contact_overview",
                    "role_context",
                    "company_context",
                    "engagement_history",
                    "recommended_messaging",
                ],
            },
        }

    def generate_company_brief(self, company_data: dict) -> dict:
        """Build a brief for a company from the fields in ``company_data``.

        Nothing is looked up. Missing inputs show as None or "Unknown".
        """
        brief_id = f"brief_{uuid.uuid4().hex[:12]}"

        name = _text(_first(company_data, "name", "company")) or "Unknown"
        domain = _text(_first(company_data, "domain", "website"))
        industry = _text(company_data.get("industry")) or "Unknown"
        employees = _number(_first(company_data, "employees", "employee_count"))
        revenue = _number(_first(company_data, "revenue", "annual_revenue"))
        tech_stack = _tech_list(_first(company_data, "tech_stack", "technologies"))
        funding = _text(_first(company_data, "funding", "funding_stage"))
        location = _text(_first(company_data, "location", "hq"))

        # Build brief
        brief = {
            "id": brief_id,
            "type": "company",
            "company": name,
            "generated_at": datetime.now().isoformat(),
            "simulated": True,
            "note": BRIEF_NOTE,
            "sections": {
                "company_overview": {
                    "name": name,
                    "domain": domain,
                    "industry": industry,
                    "location": location,
                    "description": _text(company_data.get("description")),
                    "founded": _clean(company_data.get("year_founded")) or "",
                },
                "key_metrics": {
                    "employees": int(employees) if employees is not None else None,
                    "employee_range": _employee_range(employees),
                    "revenue": revenue,
                    "revenue_range": _revenue_range(revenue),
                    "funding_stage": funding,
                    "growth_signals": _infer_growth(company_data),
                },
                "technology_stack": {
                    "detected_technologies": tech_stack,
                    "tech_category": _categorize_tech(tech_stack),
                    "implications": _tech_implications(tech_stack),
                },
                "recent_signals": _extract_signals(company_data),
                "competitive_landscape": {
                    "available": False,
                    "note": "No competitor data is collected by this module.",
                },
                "recommended_approach": _generate_approach(company_data),
            },
            "confidence_score": _compute_brief_confidence(company_data),
            "confidence_basis": "share of 7 key input fields that are filled",
            "data_completeness": _compute_completeness(company_data),
        }

        self.briefs[brief_id] = brief
        return brief

    def generate_contact_brief(self, contact_data: dict, company_data: dict = None) -> dict:
        """Build a brief for a contact from the fields in ``contact_data``.

        Role context comes from fixed rules on the job title. Nothing is looked up.
        """
        brief_id = f"contact_brief_{uuid.uuid4().hex[:12]}"

        full = " ".join(p for p in (_text(contact_data.get("first_name")), _text(contact_data.get("last_name"))) if p)
        name = _text(contact_data.get("name")) or full
        title = _text(_first(contact_data, "title", "job_title"))
        email = _text(contact_data.get("email"))
        company = _text(contact_data.get("company"))

        if company_data:
            company_context = {key: _clean(value) for key, value in company_data.items()}
        else:
            company_context = {"note": "No company data provided"}

        brief = {
            "id": brief_id,
            "type": "contact",
            "contact": name,
            "generated_at": datetime.now().isoformat(),
            "simulated": True,
            "note": BRIEF_NOTE,
            "sections": {
                "contact_overview": {
                    "name": name,
                    "title": title,
                    "email": email,
                    "company": company,
                    "seniority": _infer_seniority(title),
                    "department": _infer_department(title),
                },
                "role_context": {
                    "likely_responsibilities": _infer_responsibilities(title),
                    "likely_pain_points": _infer_pain_points(title),
                    "buying_authority": _infer_buying_authority(title),
                },
                "company_context": company_context,
                "engagement_history": {
                    "available": False,
                    "note": "No engagement data is collected by this module.",
                },
                "recommended_messaging": _generate_messaging(contact_data, company_data),
            },
            "confidence_score": _compute_brief_confidence(contact_data),
            "confidence_basis": "share of 7 key input fields that are filled",
        }

        self.briefs[brief_id] = brief
        return brief

    def generate_batch_briefs(self, df: pd.DataFrame, brief_type: str = "company") -> tuple[pd.DataFrame, dict]:
        """Build one brief per row. Each row gets its own brief id."""
        df = df.copy()
        briefs_generated = 0

        brief_ids = []
        for _, row in df.iterrows():
            data = row.to_dict()
            if brief_type == "company":
                brief = self.generate_company_brief(data)
            else:
                brief = self.generate_contact_brief(data)
            brief_ids.append(brief["id"])
            briefs_generated += 1

        df["research_brief_id"] = brief_ids

        return df, {
            "briefs_generated": briefs_generated,
            "type": brief_type,
            "simulated": True,
            "note": BRIEF_NOTE,
        }

    def get_brief(self, brief_id: str) -> dict | None:
        return self.briefs.get(brief_id)

    def list_briefs(self, limit: int = 50) -> list[dict]:
        briefs = list(self.briefs.values())
        briefs.sort(key=lambda x: x["generated_at"], reverse=True)
        return briefs[:limit]

    def get_stats(self) -> dict:
        return {
            "total_briefs": len(self.briefs),
            "company_briefs": sum(1 for b in self.briefs.values() if b["type"] == "company"),
            "contact_briefs": sum(1 for b in self.briefs.values() if b["type"] == "contact"),
        }


def _employee_range(count) -> str:
    count = _number(count)
    if not count or count < 0:
        return "Unknown"
    if count <= 10:
        return "1-10"
    elif count <= 50:
        return "11-50"
    elif count <= 200:
        return "51-200"
    elif count <= 1000:
        return "201-1000"
    elif count <= 5000:
        return "1001-5000"
    return "5000+"


def _revenue_range(revenue) -> str:
    rev = _number(revenue)
    if rev is None or rev < 0:
        return "Unknown"
    if rev < 1_000_000:
        return "<$1M"
    elif rev < 10_000_000:
        return "$1M-$10M"
    elif rev < 50_000_000:
        return "$10M-$50M"
    elif rev < 100_000_000:
        return "$50M-$100M"
    elif rev < 1_000_000_000:
        return "$100M-$1B"
    return "$1B+"


def _is_yes(value) -> bool:
    """True for a real yes: True, 1, "true", "yes", "y". Missing and "false" are no."""
    if not _filled(value):
        return False
    if isinstance(value, str):
        return value.strip().lower() in ("true", "yes", "y", "1")
    try:
        return bool(value)
    except (TypeError, ValueError):
        return False


def _infer_growth(data: dict) -> list[str]:
    signals = []
    employees = _number(_first(data, "employees", "employee_count"))
    if employees and employees > 100:
        signals.append("More than 100 employees")
    funding = _text(_first(data, "funding_stage", "funding"))
    if funding and "series" in funding.lower():
        signals.append(f"Funded: {funding}")
    if _is_yes(data.get("hiring")):
        signals.append("Currently hiring")
    return signals


def _categorize_tech(tech_stack) -> str:
    tech_lower = [t.lower() for t in _tech_list(tech_stack)]
    if not tech_lower:
        return "Unknown"
    if any(t in tech_lower for t in ["react", "angular", "vue", "next.js"]):
        return "Modern Web"
    if any(t in tech_lower for t in ["salesforce", "hubspot", "marketo"]):
        return "Marketing/Sales Tech"
    if any(t in tech_lower for t in ["aws", "gcp", "azure"]):
        return "Cloud-First"
    return "Mixed"


def _tech_implications(tech_stack) -> list[str]:
    tech_lower = [t.lower() for t in _tech_list(tech_stack)]
    if not tech_lower:
        return ["No technology data available"]
    implications = []
    if "hubspot" in tech_lower:
        implications.append("Uses HubSpot - may have marketing automation maturity")
    if "salesforce" in tech_lower:
        implications.append("Salesforce user - enterprise sales process likely")
    if "wordpress" in tech_lower:
        implications.append("WordPress site - may need marketing tech upgrades")
    if not implications:
        implications.append("No rule in this module covers the listed tools")
    return implications


def _extract_signals(data: dict) -> list[str]:
    signals = []
    if _is_yes(data.get("hiring")):
        signals.append("Currently hiring")
    if _filled(data.get("funding_stage")):
        signals.append(f"Funding: {_text(data.get('funding_stage'))}")
    if _filled(data.get("recent_news")):
        signals.append(f"Recent news: {_text(data.get('recent_news'))}")
    if not signals:
        signals.append("No signals in the data provided")
    return signals


def _generate_approach(data: dict) -> dict:
    """A fixed suggestion from company size alone."""
    employees = _number(_first(data, "employees", "employee_count"))

    approach = {
        "timing": "standard",
        "channel": "email",
        "angle": "value_proposition",
    }

    if employees and employees > 1000:
        approach["timing"] = "enterprise_cycle"
        approach["channel"] = "multi_thread"
        approach["angle"] = "roi_focused"
    elif employees and employees < 50:
        approach["timing"] = "fast_cycle"
        approach["channel"] = "direct"
        approach["angle"] = "quick_wins"

    return approach


def _infer_seniority(title) -> str:
    """Seniority from the title, matched on whole words. Blank gives "unknown"."""
    level = classify_title(_text(title)).get("seniority")
    if level is None:
        return "unknown"
    if level in ("c_level", "vp", "director", "manager", "senior"):
        return level
    return "individual_contributor"


def _infer_department(title) -> str:
    """Department from the title, matched on whole words. Blank or no match gives "other"."""
    return classify_title(_text(title)).get("department") or "other"


def _infer_responsibilities(title) -> list[str]:
    """A fixed list per department keyword. A guess, not a finding."""
    lower = _text(title).lower()
    if has_keyword(lower, ["sales"]):
        return ["Revenue targets", "Pipeline management", "Deal closing"]
    if has_keyword(lower, ["marketing"]):
        return ["Lead generation", "Brand awareness", "Campaign management"]
    if has_keyword(lower, ["engineer", "engineering"]):
        return ["System architecture", "Code development", "Technical decisions"]
    if has_keyword(lower, ["product"]):
        return ["Product roadmap", "Feature prioritization", "User research"]
    return ["Strategic planning", "Team management"]


def _infer_pain_points(title) -> list[str]:
    """A fixed list per department keyword. A guess, not a finding."""
    lower = _text(title).lower()
    if has_keyword(lower, ["sales"]):
        return ["Data quality in CRM", "Lead prioritization", "Time on research"]
    if has_keyword(lower, ["marketing"]):
        return ["Lead quality", "Attribution", "Database hygiene"]
    if has_keyword(lower, ["ops", "operations", "revops"]):
        return ["Data silos", "Manual processes", "System integrations"]
    return ["Efficiency", "Data accuracy", "Reporting"]


def _infer_buying_authority(title) -> str:
    seniority = _infer_seniority(title)
    if seniority == "c_level":
        return "decision_maker"
    if seniority in ("vp", "director"):
        return "influencer_budget_holder"
    if seniority == "manager":
        return "influencer"
    return "end_user"


def _generate_messaging(contact: dict, company: dict) -> dict:
    title = _first(contact, "title", "job_title")
    seniority = _infer_seniority(title)

    if seniority in ["c_level", "vp"]:
        return {
            "tone": "strategic",
            "focus": "business_outcomes",
            "length": "concise",
            "suggested_hook": "ROI and strategic impact",
        }
    elif seniority in ["director", "manager"]:
        return {
            "tone": "professional",
            "focus": "efficiency_gains",
            "length": "moderate",
            "suggested_hook": "Time savings and team productivity",
        }
    return {
        "tone": "friendly",
        "focus": "feature_benefits",
        "length": "brief",
        "suggested_hook": "Ease of use and quick wins",
    }


def _compute_brief_confidence(data: dict) -> float:
    """Share of 7 key input fields that are filled. It says nothing about accuracy."""
    key_fields = ["name", "company", "domain", "industry", "employees", "title", "email"]
    filled = sum(1 for f in key_fields if _filled(data.get(f)))
    return round(filled / len(key_fields), 2)


def _compute_completeness(data: dict) -> dict:
    total = len(data)
    filled = sum(1 for v in data.values() if _filled(v))
    return {
        "total_fields": total,
        "filled_fields": filled,
        "completeness_pct": round(filled / max(total, 1) * 100, 1),
    }
