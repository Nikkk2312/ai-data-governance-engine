"""AI/computed columns — add rule-based and pattern-based derived columns."""

from __future__ import annotations

import re
from datetime import datetime

import pandas as pd


class ComputedColumn:
    """Definition of a computed column."""

    def __init__(self, name: str, column_type: str, config: dict):
        self.name = name
        self.column_type = column_type  # formula, pattern, conditional, aggregate
        self.config = config

    def to_dict(self) -> dict:
        return {"name": self.name, "type": self.column_type, "config": self.config}


def add_formula_column(df: pd.DataFrame, name: str, expression: str) -> pd.DataFrame:
    """Add a column computed from a simple expression.

    Supports: field references as {field_name}, operators +, -, *, /
    Example: "{revenue} / {employees}" computes revenue per employee
    """
    df = df.copy()

    # Extract field references
    fields = re.findall(r"\{(\w+)\}", expression)
    missing = [f for f in fields if f not in df.columns]
    if missing:
        df[name] = None
        return df

    # Build computation — replace field refs with numeric series
    try:
        result = pd.Series(0.0, index=df.index)
        # Simple two-operand expressions
        if " / " in expression and len(fields) == 2:
            a = pd.to_numeric(df[fields[0]], errors="coerce").fillna(0)
            b = pd.to_numeric(df[fields[1]], errors="coerce").fillna(0)
            result = a / b.replace(0, float("nan"))
        elif " * " in expression and len(fields) == 2:
            a = pd.to_numeric(df[fields[0]], errors="coerce").fillna(0)
            b = pd.to_numeric(df[fields[1]], errors="coerce").fillna(0)
            result = a * b
        elif " + " in expression and len(fields) == 2:
            a = pd.to_numeric(df[fields[0]], errors="coerce").fillna(0)
            b = pd.to_numeric(df[fields[1]], errors="coerce").fillna(0)
            result = a + b
        elif " - " in expression and len(fields) == 2:
            a = pd.to_numeric(df[fields[0]], errors="coerce").fillna(0)
            b = pd.to_numeric(df[fields[1]], errors="coerce").fillna(0)
            result = a - b
        elif len(fields) == 1:
            result = pd.to_numeric(df[fields[0]], errors="coerce")
        else:
            result = pd.Series(None, index=df.index)

        df[name] = result
    except Exception:
        df[name] = None

    return df


def add_conditional_column(df: pd.DataFrame, name: str,
                           rules: list[dict], default=None) -> pd.DataFrame:
    """Add a column based on conditional rules (if/then logic).

    rules format: [{"condition": {"field": X, "operator": Y, "value": Z}, "result": "VALUE"}, ...]
    """
    df = df.copy()
    df[name] = default

    # Apply rules in reverse order (last match wins → first has priority)
    for rule in reversed(rules):
        cond = rule.get("condition", {})
        result = rule.get("result")
        field = cond.get("field", "")
        operator = cond.get("operator", "equals")
        value = cond.get("value", "")

        if field not in df.columns:
            continue

        if operator == "equals":
            mask = df[field].astype(str).str.lower() == str(value).lower()
        elif operator == "contains":
            mask = df[field].astype(str).str.contains(str(value), case=False, na=False)
        elif operator == "greater_than":
            mask = pd.to_numeric(df[field], errors="coerce") > float(value)
        elif operator == "less_than":
            mask = pd.to_numeric(df[field], errors="coerce") < float(value)
        elif operator == "is_empty":
            mask = df[field].isna() | (df[field].astype(str).str.strip() == "")
        elif operator == "is_not_empty":
            mask = df[field].notna() & (df[field].astype(str).str.strip() != "")
        elif operator == "matches":
            mask = df[field].astype(str).str.match(str(value), na=False)
        else:
            continue

        df.loc[mask, name] = result

    return df


def add_pattern_column(df: pd.DataFrame, name: str, source_field: str,
                       patterns: dict[str, str]) -> pd.DataFrame:
    """Add a column by matching regex patterns against a source field.

    patterns format: {"Technology": r"tech|software|saas", "Finance": r"bank|financ|insur"}
    """
    df = df.copy()
    if source_field not in df.columns:
        df[name] = None
        return df

    df[name] = "Other"
    source = df[source_field].fillna("").astype(str)

    for label, pattern in patterns.items():
        mask = source.str.contains(pattern, case=False, regex=True, na=False)
        df.loc[mask & (df[name] == "Other"), name] = label

    return df


def add_bucket_column(df: pd.DataFrame, name: str, source_field: str,
                      buckets: list[dict]) -> pd.DataFrame:
    """Add a column that buckets numeric values.

    buckets format: [{"min": 0, "max": 50, "label": "Small"}, {"min": 51, "max": 500, "label": "Mid"}, ...]
    """
    df = df.copy()
    if source_field not in df.columns:
        df[name] = None
        return df

    values = pd.to_numeric(df[source_field], errors="coerce")
    df[name] = "Unknown"

    for bucket in buckets:
        min_val = bucket.get("min", float("-inf"))
        max_val = bucket.get("max", float("inf"))
        label = bucket.get("label", f"{min_val}-{max_val}")
        mask = (values >= min_val) & (values <= max_val)
        df.loc[mask, name] = label

    return df


def add_completeness_column(df: pd.DataFrame, name: str = "row_completeness",
                            fields: list[str] = None) -> pd.DataFrame:
    """Add a column showing what % of fields are filled for each row."""
    df = df.copy()
    check_fields = fields or list(df.columns)
    valid_fields = [f for f in check_fields if f in df.columns]

    if not valid_fields:
        df[name] = 0.0
        return df

    filled = df[valid_fields].notna().sum(axis=1)
    df[name] = (filled / len(valid_fields) * 100).round(1)
    return df


def add_recency_column(df: pd.DataFrame, name: str = "days_since_update",
                       date_field: str = None) -> pd.DataFrame:
    """Add a column showing days since a date field."""
    df = df.copy()

    if date_field is None:
        # Try to find a date field
        for col in df.columns:
            if any(k in col.lower() for k in ["updated", "modified", "last_"]):
                date_field = col
                break

    if not date_field or date_field not in df.columns:
        df[name] = None
        return df

    dates = pd.to_datetime(df[date_field], errors="coerce")
    now = pd.Timestamp.now()
    df[name] = (now - dates).dt.days
    return df


def add_engagement_score(df: pd.DataFrame, name: str = "engagement_score",
                         signals: dict = None) -> pd.DataFrame:
    """Add a composite engagement score from multiple signal fields.

    signals format: {"email_opens": 2, "page_views": 1, "form_submits": 5}
    (field: weight)
    """
    df = df.copy()

    if signals is None:
        # Auto-detect engagement fields
        signals = {}
        for col in df.columns:
            if any(k in col.lower() for k in ["open", "click", "view", "visit", "submit"]):
                signals[col] = 1

    if not signals:
        df[name] = 0
        return df

    score = pd.Series(0.0, index=df.index)
    for field, weight in signals.items():
        if field in df.columns:
            values = pd.to_numeric(df[field], errors="coerce").fillna(0)
            score += values * weight

    # Normalize to 0-100
    max_score = score.max()
    if max_score > 0:
        score = (score / max_score * 100).round(1)

    df[name] = score
    return df
