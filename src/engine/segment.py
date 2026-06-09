"""Dynamic segment builder — create, evaluate, and manage record segments."""

from __future__ import annotations

import operator
from typing import Any

import pandas as pd


# Operator mapping for filter conditions
OPERATORS = {
    "equals": operator.eq,
    "not_equals": operator.ne,
    "contains": lambda a, b: b.lower() in str(a).lower() if pd.notna(a) else False,
    "not_contains": lambda a, b: b.lower() not in str(a).lower() if pd.notna(a) else True,
    "starts_with": lambda a, b: str(a).lower().startswith(b.lower()) if pd.notna(a) else False,
    "ends_with": lambda a, b: str(a).lower().endswith(b.lower()) if pd.notna(a) else False,
    "greater_than": operator.gt,
    "less_than": operator.lt,
    "greater_equal": operator.ge,
    "less_equal": operator.le,
    "is_null": lambda a, _: pd.isna(a),
    "is_not_null": lambda a, _: pd.notna(a),
    "in_list": lambda a, b: str(a).lower() in [x.lower().strip() for x in b.split(",")],
    "not_in_list": lambda a, b: str(a).lower() not in [x.lower().strip() for x in b.split(",")],
    "between": lambda a, b: float(b.split(",")[0]) <= float(a) <= float(b.split(",")[1]) if pd.notna(a) else False,
    "regex": lambda a, b: bool(__import__("re").search(b, str(a))) if pd.notna(a) else False,
}


def evaluate_condition(row: pd.Series, condition: dict) -> bool:
    """Evaluate a single filter condition against a row."""
    field = condition.get("field")
    op = condition.get("operator", "equals")
    value = condition.get("value")

    if field not in row.index:
        return False

    cell = row[field]
    op_func = OPERATORS.get(op)
    if not op_func:
        return False

    try:
        return bool(op_func(cell, value))
    except (TypeError, ValueError):
        return False


def evaluate_segment(df: pd.DataFrame, segment_config: dict) -> pd.DataFrame:
    """Evaluate a segment definition against a DataFrame.

    segment_config = {
        "name": "High-value prospects",
        "logic": "and",  # "and" or "or"
        "conditions": [
            {"field": "icp_tier", "operator": "in_list", "value": "Tier A,Tier B"},
            {"field": "email_category", "operator": "equals", "value": "valid"},
            {"field": "company_size", "operator": "greater_than", "value": 50},
        ]
    }
    """
    conditions = segment_config.get("conditions", [])
    logic = segment_config.get("logic", "and")

    if not conditions:
        return df

    mask = pd.Series([True] * len(df), index=df.index) if logic == "and" else pd.Series([False] * len(df), index=df.index)

    for condition in conditions:
        condition_mask = df.apply(lambda row: evaluate_condition(row, condition), axis=1)
        if logic == "and":
            mask = mask & condition_mask
        else:
            mask = mask | condition_mask

    return df[mask].copy()


def segment_summary(df: pd.DataFrame, segment_config: dict) -> dict:
    """Get summary statistics for a segment."""
    segment_df = evaluate_segment(df, segment_config)
    total = len(df)
    matched = len(segment_df)

    summary = {
        "name": segment_config.get("name", "Unnamed"),
        "total_records": total,
        "matched_records": matched,
        "match_percentage": round(matched / total * 100, 1) if total > 0 else 0,
        "conditions_count": len(segment_config.get("conditions", [])),
        "logic": segment_config.get("logic", "and"),
    }

    # Add field-level stats for numeric columns
    numeric_cols = segment_df.select_dtypes(include=["number"]).columns
    for col in numeric_cols[:5]:
        if col in segment_df.columns and len(segment_df) > 0:
            summary[f"avg_{col}"] = round(float(segment_df[col].mean()), 3)

    return summary


def auto_segment(df: pd.DataFrame) -> list[dict]:
    """Auto-generate useful segments from the data."""
    segments = []

    # High-quality records
    if "tier" in df.columns:
        segments.append({
            "name": "AI-Ready Records",
            "logic": "and",
            "conditions": [{"field": "tier", "operator": "equals", "value": "AI-Ready"}],
        })

    # Valid emails only
    if "email_category" in df.columns:
        segments.append({
            "name": "Valid Emails Only",
            "logic": "and",
            "conditions": [{"field": "email_category", "operator": "equals", "value": "valid"}],
        })

    # ICP Tier A
    if "icp_tier" in df.columns:
        segments.append({
            "name": "ICP Tier A (Ideal Fit)",
            "logic": "and",
            "conditions": [{"field": "icp_tier", "operator": "equals", "value": "Tier A"}],
        })

    # GDPR-affected records
    if "gdpr_flag" in df.columns:
        segments.append({
            "name": "GDPR-Affected Records",
            "logic": "and",
            "conditions": [{"field": "gdpr_flag", "operator": "equals", "value": True}],
        })

    # Stale records
    if "decay_risk" in df.columns:
        segments.append({
            "name": "Critical Decay Risk",
            "logic": "and",
            "conditions": [{"field": "decay_risk", "operator": "equals", "value": "critical"}],
        })

    # Incomplete records
    if "completeness" in df.columns:
        segments.append({
            "name": "Low Completeness (<60%)",
            "logic": "and",
            "conditions": [{"field": "completeness", "operator": "less_than", "value": 0.6}],
        })

    return segments
