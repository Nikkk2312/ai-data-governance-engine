"""Prompt management: named prompt templates with versions and placeholder rendering.

This module stores templates, keeps every version, fills in {placeholders} and
counts how often a version was rendered. It does not send a prompt to any
model and it does not compare versions against each other.
"""

from __future__ import annotations

from datetime import datetime
from copy import deepcopy


class PromptVersion:
    """A single version of a prompt."""

    def __init__(self, template: str, variables: list[str], version: int = 1):
        self.template = template
        self.variables = variables
        self.version = version
        self.created_at = datetime.now().isoformat()
        self.usage_count = 0
        self.avg_quality_score: float | None = None

    def render(self, context: dict) -> str:
        """Render the prompt with given context variables."""
        context = context if isinstance(context, dict) else {}
        result = self.template
        for var in self.variables:
            placeholder = f"{{{var}}}"
            value = context.get(var)
            # A missing value leaves an empty gap, never the text "None"
            result = result.replace(placeholder, "" if value is None else str(value))
        self.usage_count += 1
        return result

    def to_dict(self) -> dict:
        return {
            "template": self.template,
            "variables": self.variables,
            "version": self.version,
            "created_at": self.created_at,
            "usage_count": self.usage_count,
            "avg_quality_score": self.avg_quality_score,
        }


class Prompt:
    """A managed prompt with versioning."""

    def __init__(self, name: str, description: str = "", category: str = "general"):
        self.name = name
        self.description = description
        self.category = category
        self.versions: list[PromptVersion] = []
        self.active_version: int = 0
        self.created_at = datetime.now().isoformat()
        self.tags: list[str] = []

    def add_version(self, template: str, variables: list[str] = None) -> PromptVersion:
        """Add a new version of this prompt."""
        if variables is None:
            variables = self._extract_variables(template)

        version_num = len(self.versions) + 1
        pv = PromptVersion(template, variables, version_num)
        self.versions.append(pv)
        self.active_version = version_num
        return pv

    def get_active(self) -> PromptVersion | None:
        if not self.versions:
            return None
        idx = self.active_version - 1
        if 0 <= idx < len(self.versions):
            return self.versions[idx]
        return self.versions[-1]

    def render(self, context: dict) -> str:
        """Render the active version with context."""
        active = self.get_active()
        if not active:
            return ""
        return active.render(context)

    def _extract_variables(self, template: str) -> list[str]:
        """Extract {variable} placeholders from template."""
        import re
        return re.findall(r'\{(\w+)\}', template)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "category": self.category,
            "active_version": self.active_version,
            "total_versions": len(self.versions),
            "created_at": self.created_at,
            "tags": self.tags,
            "current_template": self.get_active().template if self.get_active() else None,
            "variables": self.get_active().variables if self.get_active() else [],
        }


class PromptManager:
    """Central store of prompt templates with versioning."""

    def __init__(self):
        self.prompts: dict[str, Prompt] = {}
        self._load_defaults()

    def _load_defaults(self):
        """Load default GTM-relevant prompts."""
        # Title classification
        p = self.create_prompt(
            "title_classification",
            "Classify job titles into standard categories",
            "classification",
        )
        p.add_version(
            "Classify this job title into one of these categories: "
            "[Executive, VP, Director, Manager, Individual Contributor, Other]. "
            "Title: {title}. Output only the category name.",
            ["title"],
        )

        # Industry classification
        p = self.create_prompt(
            "industry_classification",
            "Classify companies into industry verticals",
            "classification",
        )
        p.add_version(
            "Given the company name '{company}' and description '{description}', "
            "classify it into one industry: Technology, Healthcare, Finance, Manufacturing, "
            "Retail, Education, Media, Government, Consulting, Other. Output only the industry.",
            ["company", "description"],
        )

        # Duplicate adjudication
        p = self.create_prompt(
            "duplicate_adjudication",
            "Determine if two records are the same person",
            "deduplication",
        )
        p.add_version(
            "Are these the same person? Record A: {record_a}. Record B: {record_b}. "
            "Consider name similarity, company, email domain, and title. "
            "Answer: MATCH, NO_MATCH, or UNCERTAIN.",
            ["record_a", "record_b"],
        )

        # Research brief
        p = self.create_prompt(
            "research_brief",
            "Generate account research brief for sales",
            "research",
        )
        p.add_version(
            "Generate a brief sales research summary for {company} ({domain}). "
            "Include: what they do, potential pain points, and why they might need our product. "
            "Industry: {industry}. Employee count: {employees}.",
            ["company", "domain", "industry", "employees"],
        )

        # Personalized outreach
        p = self.create_prompt(
            "personalized_outreach",
            "Generate personalized outreach message",
            "outreach",
        )
        p.add_version(
            "Write a short, personalized cold email to {name} ({title} at {company}). "
            "Mention their {industry} industry and reference that they're a {company_size} company. "
            "Keep it under 100 words. Be professional but conversational.",
            ["name", "title", "company", "industry", "company_size"],
        )

    def create_prompt(self, name: str, description: str = "",
                      category: str = "general") -> Prompt:
        """Create a new managed prompt.

        A name that already exists returns the stored prompt with its versions
        kept, so a template added next becomes a new version of it. The
        description and category are updated when new ones are given.
        """
        existing = self.prompts.get(name)
        if existing is not None:
            if description:
                existing.description = description
            if category and category != "general":
                existing.category = category
            return existing
        prompt = Prompt(name, description, category)
        self.prompts[name] = prompt
        return prompt

    def get_prompt(self, name: str) -> Prompt | None:
        return self.prompts.get(name)

    def render_prompt(self, name: str, context: dict) -> dict:
        """Render a prompt by name with the given context."""
        prompt = self.prompts.get(name)
        if not prompt:
            return {"error": f"Prompt '{name}' not found"}

        rendered = prompt.render(context)
        return {
            "prompt_name": name,
            "version": prompt.active_version,
            "rendered": rendered,
            "variables_used": prompt.get_active().variables if prompt.get_active() else [],
        }

    def update_prompt(self, name: str, template: str, variables: list[str] = None) -> dict:
        """Add a new version to an existing prompt."""
        prompt = self.prompts.get(name)
        if not prompt:
            return {"error": f"Prompt '{name}' not found"}

        pv = prompt.add_version(template, variables)
        return {
            "prompt_name": name,
            "new_version": pv.version,
            "variables": pv.variables,
        }

    def list_prompts(self, category: str = None) -> list[dict]:
        """List all managed prompts."""
        prompts = list(self.prompts.values())
        if category:
            prompts = [p for p in prompts if p.category == category]
        return [p.to_dict() for p in prompts]

    def get_categories(self) -> list[str]:
        return list(set(p.category for p in self.prompts.values()))

    def get_stats(self) -> dict:
        total_usage = sum(
            sum(v.usage_count for v in p.versions)
            for p in self.prompts.values()
        )
        return {
            "total_prompts": len(self.prompts),
            "categories": self.get_categories(),
            "total_versions": sum(len(p.versions) for p in self.prompts.values()),
            "total_usage": total_usage,
        }
