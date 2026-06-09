"""Data validation rules engine — configurable, extensible quality checks."""

from __future__ import annotations

import re
from datetime import datetime

import pandas as pd


# Built-in rule definitions
BUILTIN_RULES = {
    "not_null": {
        "description": "Field must not be null/empty",
        "check": lambda val: pd.notna(val) and str(val).strip() != "",
    },
    "valid_email": {
        "description": "Must be a valid email format",
        "check": lambda val: bool(re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", str(val))) if pd.notna(val) else False,
    },
    "valid_phone": {
        "description": "Must contain only digits, +, -, (), spaces and be 7+ chars",
        "check": lambda val: bool(re.match(r"^[\+\d\s\-\(\)]{7,}$", str(val).strip())) if pd.notna(val) else False,
    },
    "valid_url": {
        "description": "Must be a valid URL or domain",
        "check": lambda val: bool(re.match(r"^(https?://)?[\w\-]+(\.[\w\-]+)+", str(val))) if pd.notna(val) else False,
    },
    "no_special_chars": {
        "description": "No special characters (letters, digits, spaces only)",
        "check": lambda val: bool(re.match(r"^[\w\s\-\.]+$", str(val))) if pd.notna(val) else True,
    },
    "min_length": {
        "description": "Minimum string length",
        "check": lambda val, min_len=2: len(str(val).strip()) >= min_len if pd.notna(val) else False,
    },
    "max_length": {
        "description": "Maximum string length",
        "check": lambda val, max_len=255: len(str(val).strip()) <= max_len if pd.notna(val) else True,
    },
    "proper_case": {
        "description": "Must start with uppercase letter",
        "check": lambda val: str(val)[0].isupper() if pd.notna(val) and str(val).strip() else True,
    },
    "no_duplicates": {
        "description": "Column values must be unique (checked at dataset level)",
        "check": None,  # Handled specially
    },
    "in_set": {
        "description": "Value must be in allowed set",
        "check": lambda val, allowed=None: str(val).strip() in (allowed or []) if pd.notna(val) else True,
    },
    "numeric_range": {
        "description": "Numeric value must be in range",
        "check": lambda val, min_val=0, max_val=float("inf"): min_val <= float(val) <= max_val if pd.notna(val) else True,
    },
    "date_format": {
        "description": "Must be a parseable date",
        "check": lambda val: _is_valid_date(val) if pd.notna(val) else True,
    },
    "not_future_date": {
        "description": "Date must not be in the future",
        "check": lambda val: _is_past_date(val) if pd.notna(val) else True,
    },
}


def _is_valid_date(val) -> bool:
    try:
        pd.to_datetime(val)
        return True
    except (ValueError, TypeError):
        return False


def _is_past_date(val) -> bool:
    try:
        return pd.to_datetime(val) <= pd.Timestamp.now()
    except (ValueError, TypeError):
        return True


def validate_column(series: pd.Series, rule_name: str, **kwargs) -> dict:
    """Validate a single column against a rule."""
    if rule_name not in BUILTIN_RULES:
        return {"rule": rule_name, "error": f"Unknown rule: {rule_name}"}

    rule = BUILTIN_RULES[rule_name]

    if rule_name == "no_duplicates":
        dupes = series.dropna().duplicated()
        failing_count = int(dupes.sum())
        failing_indices = list(dupes[dupes].index)
    else:
        check_fn = rule["check"]
        if kwargs:
            results = series.apply(lambda v: check_fn(v, **kwargs))
        else:
            results = series.apply(check_fn)
        failing_count = int((~results).sum())
        failing_indices = list(results[~results].index)

    total = len(series)
    passing = total - failing_count

    return {
        "column": series.name,
        "rule": rule_name,
        "description": rule["description"],
        "total_records": total,
        "passing": passing,
        "failing": failing_count,
        "pass_rate": round(passing / total * 100, 1) if total > 0 else 0,
        "failing_indices": failing_indices[:20],  # Cap at 20 examples
        "status": "pass" if failing_count == 0 else ("warn" if failing_count / total < 0.1 else "fail"),
    }


def validate_schema(df: pd.DataFrame, expected_columns: list[str]) -> dict:
    """Validate that expected columns exist in the DataFrame."""
    actual = set(df.columns)
    expected = set(expected_columns)

    missing = expected - actual
    extra = actual - expected

    return {
        "expected_columns": len(expected),
        "actual_columns": len(actual),
        "missing_columns": sorted(missing),
        "extra_columns": sorted(extra),
        "schema_valid": len(missing) == 0,
        "status": "pass" if len(missing) == 0 else "fail",
    }


def run_validation_rules(df: pd.DataFrame, rules_config: list[dict] = None) -> dict:
    """Run all configured validation rules on a DataFrame.

    rules_config format:
    [
        {"column": "email", "rules": ["not_null", "valid_email"]},
        {"column": "phone", "rules": ["valid_phone"]},
        {"column": "first_name", "rules": ["not_null", "proper_case", "min_length"]},
    ]
    """
    if rules_config is None:
        # Auto-detect rules based on column names
        rules_config = _auto_detect_rules(df)

    results = []
    total_checks = 0
    total_passing = 0
    total_failing = 0

    for rule_cfg in rules_config:
        col = rule_cfg["column"]
        if col not in df.columns:
            continue

        for rule_name in rule_cfg.get("rules", []):
            kwargs = rule_cfg.get("params", {}).get(rule_name, {})
            result = validate_column(df[col], rule_name, **kwargs)
            results.append(result)
            total_checks += 1
            if result["status"] == "pass":
                total_passing += 1
            else:
                total_failing += 1

    overall_score = round(total_passing / total_checks * 100, 1) if total_checks > 0 else 100

    return {
        "total_rules_checked": total_checks,
        "rules_passing": total_passing,
        "rules_failing": total_failing,
        "overall_score": overall_score,
        "status": "pass" if total_failing == 0 else ("warn" if overall_score >= 80 else "fail"),
        "results": results,
    }


def _auto_detect_rules(df: pd.DataFrame) -> list[dict]:
    """Auto-detect validation rules based on column names."""
    rules = []

    for col in df.columns:
        col_lower = col.lower()
        col_rules = []

        if any(k in col_lower for k in ["email"]) and "category" not in col_lower and "score" not in col_lower:
            col_rules = ["not_null", "valid_email"]
        elif any(k in col_lower for k in ["phone", "mobile", "tel"]) and "type" not in col_lower and "valid" not in col_lower:
            col_rules = ["valid_phone"]
        elif any(k in col_lower for k in ["website", "url", "domain"]) and "canonical" not in col_lower:
            col_rules = ["valid_url"]
        elif any(k in col_lower for k in ["first_name", "last_name"]):
            col_rules = ["not_null", "min_length"]
        elif col_lower in ("company", "company_name", "organization"):
            col_rules = ["not_null"]
        elif any(k in col_lower for k in ["date", "created", "modified", "updated"]):
            col_rules = ["date_format"]

        if col_rules:
            rules.append({"column": col, "rules": col_rules})

    return rules
