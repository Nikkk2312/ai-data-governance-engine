"""Dynamic segment builder: create, evaluate, and manage record segments.

A condition that cannot be evaluated (unknown operator, a field the data does
not have, a value the operator cannot use) matches no record. The reasons are
listed under "errors" in the segment summary.
"""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

from engine.columns import is_filled, text


def _key(value) -> str:
    """A value as text for comparison: lower case, "5.0" reads as "5", missing reads as ""."""
    if not is_filled(value):
        return ""
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return text(value).lower()


def _number(value) -> float | None:
    """A value as a number, or None when it is missing or not a number. NaN is missing."""
    if isinstance(value, bool) or not is_filled(value):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if number != number else number


def _items(value) -> list[str]:
    """The entries of a list value: a real list, or text split on commas."""
    if isinstance(value, (list, tuple, set)):
        parts = list(value)
    elif is_filled(value):
        parts = text(value).split(",")
    else:
        parts = []
    return [_key(p) for p in parts if is_filled(p)]


def _bounds(value) -> tuple[float, float] | None:
    """The low and high end of a "between" value ("10,50" or [10, 50]), or None when it is not a pair of numbers."""
    parts = list(value) if isinstance(value, (list, tuple)) else text(value).split(",") if is_filled(value) else []
    if len(parts) != 2:
        return None
    low, high = _number(parts[0]), _number(parts[1])
    if low is None or high is None:
        return None
    return low, high


_TRUE_WORDS = {"true", "yes", "1"}
_FALSE_WORDS = {"false", "no", "0"}


def _is_bool(value) -> bool:
    return isinstance(value, bool) or type(value).__name__ in ("bool_", "bool")


def _as_bool(value) -> bool | None:
    """A flag value (True, 1, "yes", "false") as a bool, or None when it is not a flag."""
    if _is_bool(value):
        return bool(value)
    key = _key(value)
    if key in _TRUE_WORDS:
        return True
    if key in _FALSE_WORDS:
        return False
    return None


def _equals(a, b) -> bool:
    """Equal as numbers when both are numbers, otherwise equal as text (case ignored). Missing equals nothing.

    When one side is a true/false flag the other is read as a flag too, so a
    column of 0 and 1, or of "yes" and "no", can be compared with True.
    """
    if not is_filled(a) or not is_filled(b):
        return False
    if _is_bool(a) or _is_bool(b):
        flag_a, flag_b = _as_bool(a), _as_bool(b)
        if flag_a is not None and flag_b is not None:
            return flag_a == flag_b
    num_a, num_b = _number(a), _number(b)
    if num_a is not None and num_b is not None:
        return num_a == num_b
    return _key(a) == _key(b)


def _compare(a, b, check) -> bool:
    """An ordered comparison: as numbers when both are numbers, as text when both are text. Missing fails."""
    if not is_filled(a) or not is_filled(b):
        return False
    num_a, num_b = _number(a), _number(b)
    if num_a is not None and num_b is not None:
        return check(num_a, num_b)
    if isinstance(a, str) and isinstance(b, str):
        return check(a.strip().lower(), b.strip().lower())
    return False


def _between(a, b) -> bool:
    number, bounds = _number(a), _bounds(b)
    return number is not None and bounds is not None and bounds[0] <= number <= bounds[1]


def _regex(a, b) -> bool:
    if not is_filled(a) or not is_filled(b):
        return False
    try:
        return bool(re.search(str(b), text(a)))
    except re.error:
        return False


# Operator mapping for filter conditions. Every operator returns False for a
# value it cannot use, and none of them raises on missing cells.
OPERATORS = {
    "equals": _equals,
    "not_equals": lambda a, b: not _equals(a, b),
    "contains": lambda a, b: is_filled(a) and is_filled(b) and _key(b) in _key(a),
    "not_contains": lambda a, b: is_filled(b) and _key(b) not in _key(a),
    "starts_with": lambda a, b: is_filled(a) and is_filled(b) and _key(a).startswith(_key(b)),
    "ends_with": lambda a, b: is_filled(a) and is_filled(b) and _key(a).endswith(_key(b)),
    "greater_than": lambda a, b: _compare(a, b, lambda x, y: x > y),
    "less_than": lambda a, b: _compare(a, b, lambda x, y: x < y),
    "greater_equal": lambda a, b: _compare(a, b, lambda x, y: x >= y),
    "less_equal": lambda a, b: _compare(a, b, lambda x, y: x <= y),
    "is_null": lambda a, _: not is_filled(a),
    "is_not_null": lambda a, _: is_filled(a),
    "in_list": lambda a, b: is_filled(a) and _key(a) in _items(b),
    "not_in_list": lambda a, b: bool(_items(b)) and _key(a) not in _items(b),
    "between": _between,
    "regex": _regex,
}

_NEEDS_NO_VALUE = {"is_null", "is_not_null"}
_LOGIC = ("and", "or")


def condition_error(condition, columns) -> str | None:
    """Why a condition cannot be evaluated against these columns, or None when it can."""
    if not isinstance(condition, dict):
        return "A condition must be an object with field, operator and value."
    field = condition.get("field")
    op = condition.get("operator", "equals")
    value = condition.get("value")
    if field is None or field not in columns:
        return f"Column '{field}' is not in the data."
    if op not in OPERATORS:
        return f"Unknown operator '{op}'. Options: {', '.join(OPERATORS)}."
    if op in _NEEDS_NO_VALUE:
        return None
    if op in ("in_list", "not_in_list"):
        return None if _items(value) else f"Operator '{op}' on '{field}' needs a list of values."
    if op == "between":
        return None if _bounds(value) else f"Operator 'between' on '{field}' needs two numbers, such as \"10,50\"."
    if not is_filled(value):
        return f"Operator '{op}' on '{field}' needs a value."
    if isinstance(value, (list, tuple, set, dict)):
        return f"Operator '{op}' on '{field}' needs a single value, not a list."
    if op == "regex":
        try:
            re.compile(str(value))
        except re.error as exc:
            return f"The pattern for '{field}' is not a valid regular expression: {exc}"
    return None


def segment_errors(df: pd.DataFrame, segment_config: dict) -> list[str]:
    """Every reason the segment definition cannot be evaluated as written."""
    config = segment_config if isinstance(segment_config, dict) else {}
    errors = []
    logic = text(config.get("logic", "and")).lower() or "and"
    if logic not in _LOGIC:
        errors.append(f"Unknown logic '{config.get('logic')}'. Options: and, or.")
    for condition in config.get("conditions") or []:
        problem = condition_error(condition, df.columns)
        if problem:
            errors.append(problem)
    return errors


def evaluate_condition(row: pd.Series, condition: dict) -> bool:
    """Evaluate a single filter condition against a row."""
    if condition_error(condition, row.index) is not None:
        return False

    cell = row[condition.get("field")]
    op_func = OPERATORS[condition.get("operator", "equals")]

    try:
        return bool(op_func(cell, condition.get("value")))
    except (TypeError, ValueError, AttributeError, IndexError, re.error):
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

    A segment with no conditions holds every record. A condition that cannot
    be evaluated matches no record, and an unknown "logic" value matches none.
    """
    config = segment_config if isinstance(segment_config, dict) else {}
    conditions = config.get("conditions") or []
    logic = text(config.get("logic", "and")).lower() or "and"

    if not conditions:
        return df

    if logic not in _LOGIC:
        return df.iloc[0:0].copy()

    mask = pd.Series(logic == "and", index=range(len(df)), dtype=bool)

    for condition in conditions:
        if condition_error(condition, df.columns) is not None:
            matches = [False] * len(df)
        else:
            op_func = OPERATORS[condition.get("operator", "equals")]
            value = condition.get("value")
            cells = df[condition["field"]]
            if isinstance(cells, pd.DataFrame):  # repeated column name: read the first
                cells = cells.iloc[:, 0]
            matches = []
            for cell in cells.tolist():
                try:
                    matches.append(bool(op_func(cell, value)))
                except (TypeError, ValueError, AttributeError, IndexError, re.error):
                    matches.append(False)
        condition_mask = pd.Series(matches, index=range(len(df)), dtype=bool)
        mask = (mask & condition_mask) if logic == "and" else (mask | condition_mask)

    return df[mask.to_numpy()].copy()


def segment_summary(df: pd.DataFrame, segment_config: dict) -> dict:
    """Get summary statistics for a segment."""
    config = segment_config if isinstance(segment_config, dict) else {}
    segment_df = evaluate_segment(df, config)
    total = len(df)
    matched = len(segment_df)

    summary = {
        "name": config.get("name", "Unnamed"),
        "total_records": total,
        "matched_records": matched,
        "match_percentage": round(matched / total * 100, 1) if total > 0 else 0,
        "conditions_count": len(config.get("conditions") or []),
        "logic": config.get("logic", "and"),
        "errors": segment_errors(df, config),
    }

    # Add field-level stats for numeric columns. A column with no values gives None, never NaN.
    numeric_cols = segment_df.select_dtypes(include=["number"]).columns
    for col in numeric_cols[:5]:
        if col in segment_df.columns and len(segment_df) > 0:
            mean = segment_df[col].mean()
            summary[f"avg_{col}"] = round(float(mean), 3) if pd.notna(mean) else None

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
