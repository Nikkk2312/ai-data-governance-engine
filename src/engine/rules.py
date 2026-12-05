"""Data validation rules engine: configurable, extensible quality checks."""

from __future__ import annotations

import numbers
import re

import pandas as pd

from engine.columns import (
    company_columns, email_columns, is_derived, is_filled, phone_columns, text, website_columns,
)


def _cell(val) -> str:
    """A cell as text for a format check. A whole float reads without ".0" (5551234567.0 is "5551234567")."""
    if not is_filled(val):
        return ""
    if isinstance(val, float) and val.is_integer():
        return str(int(val))
    return text(val)


def _in_range(val, min_val=0, max_val=float("inf")) -> bool:
    """True when the value is a number inside the range. Text that is not a number fails."""
    try:
        number = float(val)
    except (TypeError, ValueError):
        return False
    return min_val <= number <= max_val


# Built-in rule definitions
BUILTIN_RULES = {
    "not_null": {
        "description": "Field must not be null/empty",
        "check": lambda val: is_filled(val),
    },
    "valid_email": {
        "description": "Must be a valid email format",
        "check": lambda val: bool(re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", _cell(val))),
    },
    "valid_phone": {
        "description": "Must contain only digits, +, -, (), spaces and be 7+ chars",
        "check": lambda val: bool(re.match(r"^[\+\d\s\-\(\)]{7,}$", _cell(val))),
    },
    "valid_url": {
        "description": "Must be a valid URL or domain",
        "check": lambda val: bool(re.match(r"^(https?://)?[\w\-]+(\.[\w\-]+)+", _cell(val))),
    },
    "no_special_chars": {
        "description": "No special characters (letters, digits, spaces only)",
        "check": lambda val: bool(re.match(r"^[\w\s\-\.]+$", _cell(val))) if is_filled(val) else True,
    },
    "min_length": {
        "description": "Minimum string length",
        "check": lambda val, min_len=2: len(_cell(val)) >= min_len,
    },
    "max_length": {
        "description": "Maximum string length",
        "check": lambda val, max_len=255: len(_cell(val)) <= max_len,
    },
    "proper_case": {
        "description": "Must start with uppercase letter",
        "check": lambda val: _cell(val)[0].isupper() if is_filled(val) else True,
    },
    "no_duplicates": {
        "description": "Column values must be unique (checked at dataset level)",
        "check": None,  # Handled specially
    },
    "in_set": {
        "description": "Value must be in allowed set",
        "check": lambda val, allowed=None: _cell(val) in {str(a) for a in (allowed or [])} if is_filled(val) else True,
    },
    "numeric_range": {
        "description": "Numeric value must be in range",
        "check": lambda val, min_val=0, max_val=float("inf"): _in_range(val, min_val, max_val) if is_filled(val) else True,
    },
    "date_format": {
        "description": "Must be a parseable date",
        "check": lambda val: _is_valid_date(val) if is_filled(val) else True,
    },
    "not_future_date": {
        "description": "Date must not be in the future",
        "check": lambda val: _is_past_date(val) if is_filled(val) else True,
    },
}


def _parse_date(val):
    """One value as a UTC timestamp plus whether it carried a timezone. Unreadable gives (None, False)."""
    if isinstance(val, bool) or not is_filled(val):
        return None, False
    try:
        if isinstance(val, numbers.Number):
            return None, False  # a bare number is not a date
        stamp = pd.Timestamp(val) if not isinstance(val, str) else pd.to_datetime(val.strip())
    except (ValueError, TypeError, OverflowError):
        return None, False
    if stamp is pd.NaT:
        return None, False
    if stamp.tzinfo is not None:
        return stamp.tz_convert("UTC").tz_localize(None), True
    return stamp, False


def _is_valid_date(val) -> bool:
    return _parse_date(val)[0] is not None


def _is_past_date(val) -> bool:
    """True unless the value is a date after now. A date with a timezone is compared in UTC."""
    stamp, aware = _parse_date(val)
    if stamp is None:
        return True  # not a date at all: that is for the date_format rule to report
    now = pd.Timestamp.now(tz="UTC").tz_localize(None) if aware else pd.Timestamp.now()
    return stamp <= now


def _index_label(idx):
    """An index label for a report: whole numbers stay numbers, anything else is kept as text."""
    if isinstance(idx, bool):
        return str(idx)
    try:
        if float(idx) == int(idx):
            return int(idx)
    except (TypeError, ValueError, OverflowError):
        pass
    return str(idx)


def validate_column(series: pd.Series, rule_name: str, **kwargs) -> dict:
    """Validate a single column against a rule."""
    if rule_name not in BUILTIN_RULES:
        return {"rule": rule_name, "error": f"Unknown rule: {rule_name}"}

    rule = BUILTIN_RULES[rule_name]
    values = series.tolist()

    if rule_name == "no_duplicates":
        seen = set()
        failing = []
        for val in values:
            key = _cell(val)  # missing values are never duplicates of each other
            failing.append(bool(key) and key in seen)
            if key:
                seen.add(key)
    else:
        check_fn = rule["check"]
        failing = [not bool(check_fn(val, **kwargs)) for val in values]

    failing_count = sum(failing)
    failing_indices = [_index_label(idx) for idx, failed in zip(series.index, failing) if failed]

    total = len(values)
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
        "missing_columns": sorted(missing, key=str),
        "extra_columns": sorted(extra, key=str),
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

    ``overall_score`` is the share of checked values that pass, from 0 to 100.
    One bad value in a large column lowers it a little. It does not fail the
    whole rule. ``rules_passing`` and ``rules_failing`` still count rules with
    no failing value and rules with at least one, and ``rules_pass_rate`` is
    their ratio.
    """
    if rules_config is None:
        # Auto-detect rules based on column names
        rules_config = _auto_detect_rules(df)

    results = []
    total_checks = 0
    total_passing = 0
    total_failing = 0
    values_checked = 0
    values_passing = 0
    skipped = []

    for rule_cfg in rules_config:
        col = rule_cfg.get("column")
        if col not in df.columns:
            skipped.append(col)
            continue

        for rule_name in rule_cfg.get("rules", []):
            kwargs = (rule_cfg.get("params") or {}).get(rule_name, {})
            result = validate_column(df[col], rule_name, **kwargs)
            results.append(result)
            if "error" in result:
                continue
            total_checks += 1
            values_checked += result["total_records"]
            values_passing += result["passing"]
            if result["status"] == "pass":
                total_passing += 1
            else:
                total_failing += 1

    overall_score = round(values_passing / values_checked * 100, 1) if values_checked > 0 else 100
    if total_failing > 0 and overall_score >= 100:
        overall_score = 99.9  # never rounds up to a clean 100 while something fails

    return {
        "total_rules_checked": total_checks,
        "rules_passing": total_passing,
        "rules_failing": total_failing,
        "overall_score": overall_score,
        "status": "pass" if total_failing == 0 else ("warn" if overall_score >= 80 else "fail"),
        "results": results,
        "values_checked": values_checked,
        "values_passing": values_passing,
        "rules_pass_rate": round(total_passing / total_checks * 100, 1) if total_checks > 0 else 100,
        "columns_skipped": skipped,
    }


_DATE_WORDS = {"date", "created", "modified", "updated", "timestamp", "dob", "birthday", "birthdate"}


def _is_date_column_name(name: str) -> bool:
    """True when the column name says it holds a date, read as whole words ("candidate_id" does not)."""
    words = [w for w in re.split(r"[^a-z0-9]+", name.lower()) if w]
    return any(w in _DATE_WORDS for w in words) or name.lower().endswith(("_at", "_on"))


def _auto_detect_rules(df: pd.DataFrame) -> list[dict]:
    """Auto-detect validation rules based on column names.

    Email, phone, website and company columns are found with the shared column
    helpers, so engine outputs ("email_category") and look-alike names
    ("hotel", "candidate_id") get no rule.
    """
    emails = set(email_columns(df))
    phones = set(phone_columns(df))
    websites = set(website_columns(df))
    companies = set(company_columns(df))
    rules = []

    for col in df.columns:
        col_lower = str(col).lower()
        col_rules = []

        if col in emails:
            col_rules = ["not_null", "valid_email"]
        elif col in phones:
            col_rules = ["valid_phone"]
        elif col in websites:
            col_rules = ["valid_url"]
        elif col_lower in ("first_name", "last_name", "firstname", "lastname"):
            col_rules = ["not_null", "min_length"]
        elif col in companies:
            col_rules = ["not_null"]
        elif (_is_date_column_name(col_lower) and not is_derived(col)
              and not pd.api.types.is_numeric_dtype(df[col].dtype)):
            col_rules = ["date_format"]

        if col_rules:
            rules.append({"column": col, "rules": col_rules})

    return rules
