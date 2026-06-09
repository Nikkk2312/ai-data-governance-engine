"""Bulk field operations — conditional updates, clearing, transformations at scale."""

from __future__ import annotations

import re
from datetime import datetime

import pandas as pd


def bulk_update(df: pd.DataFrame, field: str, value,
                condition: dict = None) -> tuple[pd.DataFrame, int]:
    """Set a field to a value, optionally filtered by condition.

    condition format: {"field": "status", "operator": "equals", "value": "inactive"}
    """
    df = df.copy()
    mask = _build_mask(df, condition)
    affected = int(mask.sum())
    df.loc[mask, field] = value
    return df, affected


def bulk_clear(df: pd.DataFrame, fields: list[str],
               condition: dict = None) -> tuple[pd.DataFrame, int]:
    """Clear (set to NaN) specified fields, optionally filtered."""
    df = df.copy()
    mask = _build_mask(df, condition)
    affected = int(mask.sum())
    for field in fields:
        if field in df.columns:
            df.loc[mask, field] = None
    return df, affected


def bulk_transform(df: pd.DataFrame, field: str, operation: str,
                   params: dict = None) -> tuple[pd.DataFrame, int]:
    """Apply a transformation to a field.

    Operations: uppercase, lowercase, trim, prefix, suffix, replace, strip_special,
                extract_numbers, title_case, remove_duplicates
    """
    df = df.copy()
    params = params or {}

    if field not in df.columns:
        return df, 0

    series = df[field].copy()
    non_null = series.notna()
    affected = int(non_null.sum())

    if operation == "uppercase":
        series[non_null] = series[non_null].astype(str).str.upper()
    elif operation == "lowercase":
        series[non_null] = series[non_null].astype(str).str.lower()
    elif operation == "trim":
        series[non_null] = series[non_null].astype(str).str.strip()
    elif operation == "title_case":
        series[non_null] = series[non_null].astype(str).str.title()
    elif operation == "prefix":
        prefix = params.get("text", "")
        series[non_null] = prefix + series[non_null].astype(str)
    elif operation == "suffix":
        suffix = params.get("text", "")
        series[non_null] = series[non_null].astype(str) + suffix
    elif operation == "replace":
        find = params.get("find", "")
        replace_with = params.get("replace", "")
        series[non_null] = series[non_null].astype(str).str.replace(find, replace_with, regex=False)
    elif operation == "regex_replace":
        pattern = params.get("pattern", "")
        replace_with = params.get("replace", "")
        series[non_null] = series[non_null].astype(str).str.replace(pattern, replace_with, regex=True)
    elif operation == "strip_special":
        series[non_null] = series[non_null].astype(str).str.replace(r"[^a-zA-Z0-9\s@._\-]", "", regex=True)
    elif operation == "extract_numbers":
        series[non_null] = series[non_null].astype(str).str.replace(r"[^\d]", "", regex=True)
    elif operation == "truncate":
        max_len = params.get("max_length", 100)
        series[non_null] = series[non_null].astype(str).str[:max_len]
    else:
        affected = 0

    df[field] = series
    return df, affected


def bulk_copy(df: pd.DataFrame, source_field: str, target_field: str,
              overwrite: bool = False) -> tuple[pd.DataFrame, int]:
    """Copy values from one field to another."""
    df = df.copy()
    if source_field not in df.columns:
        return df, 0

    if overwrite or target_field not in df.columns:
        df[target_field] = df[source_field]
        return df, int(df[source_field].notna().sum())
    else:
        # Only copy where target is null
        mask = df[target_field].isna() & df[source_field].notna()
        df.loc[mask, target_field] = df.loc[mask, source_field]
        return df, int(mask.sum())


def bulk_split(df: pd.DataFrame, field: str, delimiter: str = " ",
               new_fields: list[str] = None) -> tuple[pd.DataFrame, int]:
    """Split a field into multiple new fields."""
    df = df.copy()
    if field not in df.columns:
        return df, 0

    parts = df[field].astype(str).str.split(delimiter, expand=True)
    affected = int(df[field].notna().sum())

    if new_fields:
        for i, name in enumerate(new_fields):
            if i < parts.shape[1]:
                df[name] = parts[i]
    else:
        for i in range(min(parts.shape[1], 5)):
            df[f"{field}_part_{i+1}"] = parts[i]

    return df, affected


def bulk_merge_fields(df: pd.DataFrame, fields: list[str], target: str,
                      separator: str = " ") -> tuple[pd.DataFrame, int]:
    """Merge multiple fields into one."""
    df = df.copy()
    valid_fields = [f for f in fields if f in df.columns]
    if not valid_fields:
        return df, 0

    df[target] = df[valid_fields].apply(
        lambda row: separator.join(str(v) for v in row if pd.notna(v) and str(v).strip()),
        axis=1
    )
    return df, int(df[target].astype(str).str.strip().ne("").sum())


def conditional_fill(df: pd.DataFrame, field: str,
                     rules: list[dict]) -> tuple[pd.DataFrame, int]:
    """Fill a field based on conditional rules.

    rules format: [{"condition": {...}, "value": "X"}, ...]
    """
    df = df.copy()
    total_affected = 0

    for rule in rules:
        condition = rule.get("condition", {})
        value = rule.get("value")
        mask = _build_mask(df, condition) & df[field].isna()
        affected = int(mask.sum())
        total_affected += affected
        df.loc[mask, field] = value

    return df, total_affected


def _build_mask(df: pd.DataFrame, condition: dict = None) -> pd.Series:
    """Build a boolean mask from a condition dict."""
    if not condition:
        return pd.Series(True, index=df.index)

    field = condition.get("field", "")
    operator = condition.get("operator", "equals")
    value = condition.get("value", "")

    if field not in df.columns:
        return pd.Series(True, index=df.index)

    col = df[field]

    if operator == "equals":
        return col.astype(str).str.lower() == str(value).lower()
    elif operator == "not_equals":
        return col.astype(str).str.lower() != str(value).lower()
    elif operator == "contains":
        return col.astype(str).str.contains(str(value), case=False, na=False)
    elif operator == "not_contains":
        return ~col.astype(str).str.contains(str(value), case=False, na=False)
    elif operator == "starts_with":
        return col.astype(str).str.startswith(str(value))
    elif operator == "is_empty":
        return col.isna() | (col.astype(str).str.strip() == "")
    elif operator == "is_not_empty":
        return col.notna() & (col.astype(str).str.strip() != "")
    elif operator == "greater_than":
        return pd.to_numeric(col, errors="coerce") > float(value)
    elif operator == "less_than":
        return pd.to_numeric(col, errors="coerce") < float(value)
    else:
        return pd.Series(True, index=df.index)
