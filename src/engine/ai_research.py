"""AI research agent — autonomous company/contact research."""

from __future__ import annotations

from datetime import datetime

import pandas as pd


class AIResearchAgent:
    """Generates research briefs from available data (no external API needed)."""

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
        """Generate a research brief for a company from available data."""
        brief_id = f"brief_{datetime.now().strftime('%Y%m%d%H%M%S')}"

        name = company_data.get("name", company_data.get("company", "Unknown"))
        domain = company_data.get("domain", company_data.get("website", ""))
        industry = company_data.get("industry", "Unknown")
        employees = company_data.get("employees", company_data.get("employee_count", 0))
        revenue = company_data.get("revenue", company_data.get("annual_revenue", 0))
        tech_stack = company_data.get("tech_stack", company_data.get("technologies", []))
        funding = company_data.get("funding", company_data.get("funding_stage", ""))
        location = company_data.get("location", company_data.get("hq", ""))

        # Build brief
        brief = {
            "id": brief_id,
            "type": "company",
            "company": name,
            "generated_at": datetime.now().isoformat(),
            "sections": {
                "company_overview": {
                    "name": name,
                    "domain": domain,
                    "industry": industry,
                    "location": location,
                    "description": company_data.get("description", ""),
                    "founded": company_data.get("year_founded", ""),
                },
                "key_metrics": {
                    "employees": employees,
                    "employee_range": _employee_range(employees),
                    "revenue": revenue,
                    "revenue_range": _revenue_range(revenue),
                    "funding_stage": funding,
                    "growth_signals": _infer_growth(company_data),
                },
                "technology_stack": {
                    "detected_technologies": tech_stack if isinstance(tech_stack, list) else [],
                    "tech_category": _categorize_tech(tech_stack),
                    "implications": _tech_implications(tech_stack),
                },
                "recent_signals": _extract_signals(company_data),
                "recommended_approach": _generate_approach(company_data),
            },
            "confidence_score": _compute_brief_confidence(company_data),
            "data_completeness": _compute_completeness(company_data),
        }

        self.briefs[brief_id] = brief
        return brief

    def generate_contact_brief(self, contact_data: dict, company_data: dict = None) -> dict:
        """Generate a research brief for a contact."""
        brief_id = f"contact_brief_{datetime.now().strftime('%Y%m%d%H%M%S')}"

        name = contact_data.get("name", f"{contact_data.get('first_name', '')} {contact_data.get('last_name', '')}".strip())
        title = contact_data.get("title", contact_data.get("job_title", ""))
        email = contact_data.get("email", "")
        company = contact_data.get("company", "")

        brief = {
            "id": brief_id,
            "type": "contact",
            "contact": name,
            "generated_at": datetime.now().isoformat(),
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
                "company_context": company_data or {"note": "No company data provided"},
                "recommended_messaging": _generate_messaging(contact_data, company_data),
            },
            "confidence_score": _compute_brief_confidence(contact_data),
        }

        self.briefs[brief_id] = brief
        return brief

    def generate_batch_briefs(self, df: pd.DataFrame, brief_type: str = "company") -> tuple[pd.DataFrame, dict]:
        """Generate briefs for all records in a DataFrame."""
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


def _employee_range(count: int) -> str:
    if not count:
        return "Unknown"
    if count < 10:
        return "1-10"
    elif count < 50:
        return "11-50"
    elif count < 200:
        return "51-200"
    elif count < 1000:
        return "201-1000"
    elif count < 5000:
        return "1001-5000"
    return "5000+"


def _revenue_range(revenue) -> str:
    try:
        rev = float(revenue)
    except (ValueError, TypeError):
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


def _infer_growth(data: dict) -> list[str]:
    signals = []
    employees = data.get("employees", 0)
    if employees and int(employees) > 100:
        signals.append("Established company")
    funding = data.get("funding_stage", "")
    if funding and "series" in str(funding).lower():
        signals.append(f"Funded: {funding}")
    if data.get("hiring", False):
        signals.append("Currently hiring")
    return signals


def _categorize_tech(tech_stack) -> str:
    if not tech_stack:
        return "Unknown"
    if isinstance(tech_stack, str):
        tech_stack = [tech_stack]
    tech_lower = [t.lower() for t in tech_stack]
    if any(t in tech_lower for t in ["react", "angular", "vue", "next.js"]):
        return "Modern Web"
    if any(t in tech_lower for t in ["salesforce", "hubspot", "marketo"]):
        return "Marketing/Sales Tech"
    if any(t in tech_lower for t in ["aws", "gcp", "azure"]):
        return "Cloud-First"
    return "Mixed"


def _tech_implications(tech_stack) -> list[str]:
    if not tech_stack:
        return ["No technology data available"]
    implications = []
    if isinstance(tech_stack, str):
        tech_stack = [tech_stack]
    tech_lower = [t.lower() for t in tech_stack]
    if "hubspot" in tech_lower:
        implications.append("Uses HubSpot - may have marketing automation maturity")
    if "salesforce" in tech_lower:
        implications.append("Salesforce user - enterprise sales process likely")
    if "wordpress" in tech_lower:
        implications.append("WordPress site - may need marketing tech upgrades")
    if not implications:
        implications.append("Standard technology footprint")
    return implications


def _extract_signals(data: dict) -> list[str]:
    signals = []
    if data.get("hiring"):
        signals.append("Currently hiring")
    if data.get("funding_stage"):
        signals.append(f"Funding: {data['funding_stage']}")
    if data.get("recent_news"):
        signals.append(f"Recent news: {data['recent_news']}")
    if not signals:
        signals.append("No recent signals detected")
    return signals


def _generate_approach(data: dict) -> dict:
    industry = data.get("industry", "").lower()
    employees = data.get("employees", 0)

    approach = {
        "timing": "standard",
        "channel": "email",
        "angle": "value_proposition",
    }

    if employees and int(employees) > 1000:
        approach["timing"] = "enterprise_cycle"
        approach["channel"] = "multi_thread"
        approach["angle"] = "roi_focused"
    elif employees and int(employees) < 50:
        approach["timing"] = "fast_cycle"
        approach["channel"] = "direct"
        approach["angle"] = "quick_wins"

    return approach


def _infer_seniority(title: str) -> str:
    lower = title.lower()
    if any(x in lower for x in ["chief", "ceo", "cfo", "cto", "cmo", "president", "founder"]):
        return "c_level"
    if any(x in lower for x in ["vp", "vice president", "svp"]):
        return "vp"
    if "director" in lower or "head of" in lower:
        return "director"
    if "manager" in lower or "lead" in lower:
        return "manager"
    if "senior" in lower or "sr" in lower:
        return "senior"
    return "individual_contributor"


def _infer_department(title: str) -> str:
    lower = title.lower()
    if any(x in lower for x in ["sales", "account exec", "sdr", "bdr"]):
        return "sales"
    if any(x in lower for x in ["marketing", "growth", "demand"]):
        return "marketing"
    if any(x in lower for x in ["engineer", "developer", "software"]):
        return "engineering"
    if any(x in lower for x in ["product"]):
        return "product"
    if any(x in lower for x in ["finance", "accounting"]):
        return "finance"
    return "other"


def _infer_responsibilities(title: str) -> list[str]:
    lower = title.lower()
    if "sales" in lower:
        return ["Revenue targets", "Pipeline management", "Deal closing"]
    if "marketing" in lower:
        return ["Lead generation", "Brand awareness", "Campaign management"]
    if "engineer" in lower:
        return ["System architecture", "Code development", "Technical decisions"]
    if "product" in lower:
        return ["Product roadmap", "Feature prioritization", "User research"]
    return ["Strategic planning", "Team management"]


def _infer_pain_points(title: str) -> list[str]:
    lower = title.lower()
    if "sales" in lower:
        return ["Data quality in CRM", "Lead prioritization", "Time on research"]
    if "marketing" in lower:
        return ["Lead quality", "Attribution", "Database hygiene"]
    if "ops" in lower or "operations" in lower:
        return ["Data silos", "Manual processes", "System integrations"]
    return ["Efficiency", "Data accuracy", "Reporting"]


def _infer_buying_authority(title: str) -> str:
    lower = title.lower()
    if any(x in lower for x in ["chief", "ceo", "cfo", "president", "founder"]):
        return "decision_maker"
    if any(x in lower for x in ["vp", "vice president", "director", "head"]):
        return "influencer_budget_holder"
    if "manager" in lower:
        return "influencer"
    return "end_user"


def _generate_messaging(contact: dict, company: dict) -> dict:
    title = contact.get("title", contact.get("job_title", ""))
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
    """Compute confidence based on data completeness."""
    key_fields = ["name", "company", "domain", "industry", "employees", "title", "email"]
    filled = sum(1 for f in key_fields if data.get(f))
    return round(filled / len(key_fields), 2)


def _compute_completeness(data: dict) -> dict:
    total = len(data)
    filled = sum(1 for v in data.values() if v and str(v).strip())
    return {
        "total_fields": total,
        "filled_fields": filled,
        "completeness_pct": round(filled / max(total, 1) * 100, 1),
    }
