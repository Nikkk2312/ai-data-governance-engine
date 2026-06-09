"""Custom standardization templates — reusable, shareable rule sets."""

from __future__ import annotations

import re
from datetime import datetime

import pandas as pd


class StandardizationRule:
    """A single standardization rule."""

    def __init__(self, name: str, field_pattern: str, operation: str, params: dict = None):
        self.name = name
        self.field_pattern = field_pattern  # regex pattern to match column names
        self.operation = operation
        self.params = params or {}

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "field_pattern": self.field_pattern,
            "operation": self.operation,
            "params": self.params,
        }


class StandardizationTemplate:
    """A reusable template containing multiple standardization rules."""

    def __init__(self, name: str, description: str = ""):
        self.id = f"tmpl_{hash(name) % 100000:05d}"
        self.name = name
        self.description = description
        self.rules: list[StandardizationRule] = []
        self.created_at = datetime.now().isoformat()
        self.version = 1
        self.apply_count = 0

    def add_rule(self, name: str, field_pattern: str, operation: str, params: dict = None):
        self.rules.append(StandardizationRule(name, field_pattern, operation, params))

    def apply(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        """Apply all rules in this template to a DataFrame."""
        df = df.copy()
        changes = {}

        for rule in self.rules:
            matching_cols = [c for c in df.columns if re.search(rule.field_pattern, c, re.IGNORECASE)]

            for col in matching_cols:
                before_nulls = df[col].isna().sum()
                df[col] = self._apply_operation(df[col], rule.operation, rule.params)
                changes[f"{rule.name}:{col}"] = {
                    "operation": rule.operation,
                    "column": col,
                    "rows_affected": len(df),
                }

        self.apply_count += 1

        return df, {
            "template": self.name,
            "rules_applied": len(self.rules),
            "columns_affected": len(changes),
            "changes": changes,
        }

    def _apply_operation(self, series: pd.Series, operation: str, params: dict) -> pd.Series:
        """Apply a single operation to a series."""
        if operation == "lowercase":
            return series.astype(str).str.lower().where(series.notna(), None)
        elif operation == "uppercase":
            return series.astype(str).str.upper().where(series.notna(), None)
        elif operation == "title_case":
            return series.astype(str).str.title().where(series.notna(), None)
        elif operation == "trim":
            return series.astype(str).str.strip().where(series.notna(), None)
        elif operation == "replace":
            find = params.get("find", "")
            replace_with = params.get("replace", "")
            return series.astype(str).str.replace(find, replace_with, regex=False).where(series.notna(), None)
        elif operation == "regex_replace":
            pattern = params.get("pattern", "")
            replace_with = params.get("replace", "")
            return series.astype(str).str.replace(pattern, replace_with, regex=True).where(series.notna(), None)
        elif operation == "prefix":
            prefix = params.get("value", "")
            return series.apply(lambda x: f"{prefix}{x}" if pd.notna(x) else x)
        elif operation == "suffix":
            suffix = params.get("value", "")
            return series.apply(lambda x: f"{x}{suffix}" if pd.notna(x) else x)
        elif operation == "truncate":
            max_len = params.get("max_length", 255)
            return series.astype(str).str[:max_len].where(series.notna(), None)
        elif operation == "remove_special":
            return series.astype(str).str.replace(r'[^a-zA-Z0-9\s@._-]', '', regex=True).where(series.notna(), None)
        elif operation == "normalize_whitespace":
            return series.astype(str).str.replace(r'\s+', ' ', regex=True).str.strip().where(series.notna(), None)
        elif operation == "extract_domain":
            return series.apply(
                lambda x: str(x).split("@")[-1].lower() if pd.notna(x) and "@" in str(x) else x
            )
        elif operation == "map_values":
            mapping = params.get("mapping", {})
            return series.map(lambda x: mapping.get(str(x).strip(), x) if pd.notna(x) else x)
        return series

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "rules_count": len(self.rules),
            "rules": [r.to_dict() for r in self.rules],
            "created_at": self.created_at,
            "version": self.version,
            "apply_count": self.apply_count,
        }


class TemplateManager:
    """Manages standardization templates."""

    def __init__(self):
        self.templates: dict[str, StandardizationTemplate] = {}
        self._load_built_in_templates()

    def _load_built_in_templates(self):
        """Load built-in templates."""
        # Email cleanup template
        t = StandardizationTemplate("email_cleanup", "Standard email field cleanup")
        t.add_rule("lowercase_email", "email", "lowercase")
        t.add_rule("trim_email", "email", "trim")
        t.add_rule("remove_spaces", "email", "regex_replace", {"pattern": r"\s+", "replace": ""})
        self.templates[t.id] = t

        # Name formatting template
        t = StandardizationTemplate("name_formatting", "Standardize name fields")
        t.add_rule("title_case_names", "(first|last|full).*name", "title_case")
        t.add_rule("trim_names", "name", "trim")
        t.add_rule("normalize_ws", "name", "normalize_whitespace")
        self.templates[t.id] = t

        # Company cleanup template
        t = StandardizationTemplate("company_cleanup", "Standardize company fields")
        t.add_rule("trim_company", "company|org", "trim")
        t.add_rule("normalize_ws", "company|org", "normalize_whitespace")
        self.templates[t.id] = t

        # Phone formatting template
        t = StandardizationTemplate("phone_cleanup", "Clean phone fields")
        t.add_rule("trim_phone", "phone|tel|mobile", "trim")
        t.add_rule("remove_special", "phone|tel|mobile", "regex_replace",
                   {"pattern": r"[^\d+\-() ]", "replace": ""})
        self.templates[t.id] = t

        # Full GTM cleanup
        t = StandardizationTemplate("gtm_full_cleanup", "Complete GTM data standardization")
        t.add_rule("lowercase_email", "email", "lowercase")
        t.add_rule("trim_email", "email", "trim")
        t.add_rule("title_names", "(first|last|full).*name", "title_case")
        t.add_rule("trim_all", ".*", "trim")
        t.add_rule("normalize_ws_all", ".*", "normalize_whitespace")
        self.templates[t.id] = t

    def create_template(self, name: str, description: str = "",
                        rules: list[dict] = None) -> StandardizationTemplate:
        """Create a new custom template."""
        t = StandardizationTemplate(name, description)
        if rules:
            for rule in rules:
                t.add_rule(
                    rule.get("name", "rule"),
                    rule.get("field_pattern", ".*"),
                    rule.get("operation", "trim"),
                    rule.get("params"),
                )
        self.templates[t.id] = t
        return t

    def apply_template(self, template_id: str, df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        """Apply a template to a DataFrame."""
        if template_id not in self.templates:
            # Try matching by name
            for tid, t in self.templates.items():
                if t.name == template_id:
                    template_id = tid
                    break
            else:
                return df, {"error": f"Template '{template_id}' not found"}

        return self.templates[template_id].apply(df)

    def list_templates(self) -> list[dict]:
        """List all templates."""
        return [t.to_dict() for t in self.templates.values()]

    def get_template(self, template_id: str) -> dict | None:
        t = self.templates.get(template_id)
        return t.to_dict() if t else None
