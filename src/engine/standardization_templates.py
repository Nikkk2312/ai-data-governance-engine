"""Custom standardization templates: reusable, shareable rule sets.

A rule names the columns it applies to with ``field_pattern``. That is either
a regular expression matched against the column name, or one of these column
groups, which are resolved by ``engine.columns`` and so never pick up look-alike
names ("hotel" for "tel", "phone_line_type" for "phone"):

    @email   @phone   @person_name   @company

Rules only change text. Number, boolean and date columns are left as they are,
and so are empty cells.
"""

from __future__ import annotations

import re
from datetime import datetime

import pandas as pd

from engine.columns import (
    company_columns, email_columns, is_text_column, person_name_columns, phone_columns,
)

COLUMN_GROUPS = {
    "@email": email_columns,
    "@phone": phone_columns,
    "@person_name": person_name_columns,
    "@company": company_columns,
}


def _template_id(name: str) -> str:
    """A readable id that is the same in every process (no hash seed, no clock)."""
    slug = re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")
    return f"tmpl_{slug or 'unnamed'}"


class StandardizationRule:
    """A single standardization rule."""

    def __init__(self, name: str, field_pattern: str, operation: str, params: dict = None):
        self.name = name
        self.field_pattern = field_pattern  # regex on column names, or a column group such as "@phone"
        self.operation = operation
        self.params = params or {}

    def matching_columns(self, df: pd.DataFrame) -> list:
        """Columns of ``df`` this rule applies to."""
        if self.field_pattern in COLUMN_GROUPS:
            return list(COLUMN_GROUPS[self.field_pattern](df))
        try:
            pattern = re.compile(self.field_pattern, re.IGNORECASE)
        except (re.error, TypeError):
            return []
        return [c for c in df.columns if pattern.search(str(c))]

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
        self.id = _template_id(name)
        self.name = name
        self.description = description
        self.rules: list[StandardizationRule] = []
        self.created_at = datetime.now().isoformat()
        self.version = 1
        self.apply_count = 0

    def add_rule(self, name: str, field_pattern: str, operation: str, params: dict = None):
        self.rules.append(StandardizationRule(name, field_pattern, operation, params))

    def apply(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        """Apply all rules in this template to a DataFrame.

        ``rows_affected`` is the number of cells a rule really changed.
        """
        df = df.copy()
        changes = {}
        skipped = []

        for rule in self.rules:
            for col in rule.matching_columns(df):
                if not is_text_column(df[col]):
                    # Text rules do not apply to number, boolean or date columns
                    skipped.append({"rule": rule.name, "column": col, "reason": "not a text column"})
                    continue
                before = df[col]
                after = self._apply_operation(before, rule.operation, rule.params)
                both_empty = before.isna() & after.isna()
                same = (before == after).fillna(False).astype(bool)
                rows_changed = int((~(same | both_empty)).sum())
                df[col] = after
                changes[f"{rule.name}:{col}"] = {
                    "operation": rule.operation,
                    "column": col,
                    "rows_affected": rows_changed,
                }

        self.apply_count += 1

        return df, {
            "template": self.name,
            "rules_applied": len(self.rules),
            "columns_affected": len({c["column"] for c in changes.values()}),
            "changes": changes,
            "columns_skipped": skipped,
        }

    def _apply_operation(self, series: pd.Series, operation: str, params: dict) -> pd.Series:
        """Apply a single operation to a series. Only text cells change."""
        params = params or {}

        def each(fn) -> pd.Series:
            return series.map(lambda x: fn(x) if isinstance(x, str) else x)

        if operation == "lowercase":
            return each(str.lower)
        elif operation == "uppercase":
            return each(str.upper)
        elif operation == "title_case":
            return each(str.title)
        elif operation == "trim":
            return each(str.strip)
        elif operation == "replace":
            find = str(params.get("find", ""))
            replace_with = str(params.get("replace", ""))
            if not find:
                return series
            return each(lambda x: x.replace(find, replace_with))
        elif operation == "regex_replace":
            replace_with = str(params.get("replace", ""))
            try:
                pattern = re.compile(str(params.get("pattern", "")))
            except re.error:
                return series  # a pattern that does not compile changes nothing
            return each(lambda x: pattern.sub(replace_with, x))
        elif operation == "prefix":
            prefix = str(params.get("value", ""))
            return each(lambda x: f"{prefix}{x}")
        elif operation == "suffix":
            suffix = str(params.get("value", ""))
            return each(lambda x: f"{x}{suffix}")
        elif operation == "truncate":
            max_len = params.get("max_length", 255)
            return each(lambda x: x[:max_len])
        elif operation == "remove_special":
            return each(lambda x: re.sub(r"[^a-zA-Z0-9\s@._-]", "", x))
        elif operation == "normalize_whitespace":
            return each(lambda x: re.sub(r"\s+", " ", x).strip())
        elif operation == "extract_domain":
            return each(lambda x: x.split("@")[-1].lower() if "@" in x else x)
        elif operation == "map_values":
            mapping = params.get("mapping", {})
            return each(lambda x: mapping.get(x.strip(), x))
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
        t.add_rule("lowercase_email", "@email", "lowercase")
        t.add_rule("trim_email", "@email", "trim")
        t.add_rule("remove_spaces", "@email", "regex_replace", {"pattern": r"\s+", "replace": ""})
        self.templates[t.id] = t

        # Name formatting template
        t = StandardizationTemplate("name_formatting", "Standardize name fields")
        t.add_rule("title_case_names", "@person_name", "title_case")
        t.add_rule("trim_names", "@person_name", "trim")
        t.add_rule("normalize_ws", "@person_name", "normalize_whitespace")
        self.templates[t.id] = t

        # Company cleanup template
        t = StandardizationTemplate("company_cleanup", "Standardize company fields")
        t.add_rule("trim_company", "@company", "trim")
        t.add_rule("normalize_ws", "@company", "normalize_whitespace")
        self.templates[t.id] = t

        # Phone formatting template
        t = StandardizationTemplate("phone_cleanup", "Clean phone fields")
        t.add_rule("remove_special", "@phone", "regex_replace",
                   {"pattern": r"[^\d+\-() ]", "replace": ""})
        t.add_rule("trim_phone", "@phone", "trim")
        self.templates[t.id] = t

        # Full GTM cleanup
        t = StandardizationTemplate("gtm_full_cleanup", "Complete GTM data standardization")
        t.add_rule("lowercase_email", "@email", "lowercase")
        t.add_rule("trim_email", "@email", "trim")
        t.add_rule("title_names", "@person_name", "title_case")
        t.add_rule("trim_all", ".*", "trim")
        t.add_rule("normalize_ws_all", ".*", "normalize_whitespace")
        self.templates[t.id] = t

    def create_template(self, name: str, description: str = "",
                        rules: list[dict] = None) -> StandardizationTemplate:
        """Create a new custom template.

        A template with the same name is replaced. Two different names that
        would get the same id ("My Rules", "My-Rules") get separate ids.
        """
        t = StandardizationTemplate(name, description)
        base_id, counter = t.id, 2
        while t.id in self.templates and self.templates[t.id].name != name:
            t.id = f"{base_id}_{counter}"
            counter += 1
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
