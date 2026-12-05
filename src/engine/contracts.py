"""Data contracts: quality rules a dataset must meet, and a checker for them.

A contract passes only when every check passes. Each failed check is listed
under ``violations`` with a severity ("error" or "warning"), and both kinds
make ``passed`` False. Custom rules are stored for documentation only and are
never run: they are listed under ``custom_rules_not_evaluated``.
"""

from __future__ import annotations

import re
from datetime import datetime

import pandas as pd

# A time that states its own zone: "...Z", "...+05:30", "...-0800", "... UTC"
_HAS_ZONE = re.compile(r"(?:Z|UTC|GMT|[+-]\d{2}:?\d{2})\s*$", re.IGNORECASE)


class DataContract:
    """Defines expectations for a dataset: schema, quality thresholds and freshness."""

    def __init__(self, name: str, version: str = "1.0", owner: str = None):
        self.name = name
        self.version = version
        self.owner = owner
        self.created_at = datetime.now().isoformat()
        self.schema_rules: list[dict] = []
        self.quality_rules: list[dict] = []
        self.freshness_rules: list[dict] = []
        self.custom_rules: list[dict] = []

    def expect_columns(self, columns: list[str], strict: bool = False):
        """Define expected columns. If strict=True, no extra columns allowed."""
        self.schema_rules.append({
            "type": "expected_columns",
            "columns": columns,
            "strict": strict,
        })
        return self

    def expect_column_type(self, column: str, dtype: str):
        """Expect a column to be of a specific type (numeric, string, datetime, boolean)."""
        self.schema_rules.append({
            "type": "column_type",
            "column": column,
            "expected_dtype": dtype,
        })
        return self

    def expect_not_null(self, column: str, threshold: float = 1.0):
        """Expect a column to be non-null at least threshold% of the time."""
        self.quality_rules.append({
            "type": "not_null",
            "column": column,
            "threshold": threshold,
        })
        return self

    def expect_unique(self, column: str, threshold: float = 1.0):
        """Expect the filled values of a column to be unique (threshold=1.0 means 100% unique).

        Blank cells are not counted: use ``expect_not_null`` for those.
        """
        self.quality_rules.append({
            "type": "unique",
            "column": column,
            "threshold": threshold,
        })
        return self

    def expect_values_in(self, column: str, allowed_values: list):
        """Expect column values to be within an allowed set."""
        self.quality_rules.append({
            "type": "values_in",
            "column": column,
            "allowed_values": allowed_values,
        })
        return self

    def expect_range(self, column: str, min_val=None, max_val=None):
        """Expect column values to be numbers within a range. Text that is not a number fails."""
        self.quality_rules.append({
            "type": "range",
            "column": column,
            "min": min_val,
            "max": max_val,
        })
        return self

    def expect_pattern(self, column: str, regex: str):
        """Expect string column to match a regex pattern (matched from the start of the value)."""
        self.quality_rules.append({
            "type": "pattern",
            "column": column,
            "regex": regex,
        })
        return self

    def expect_row_count(self, min_rows: int = None, max_rows: int = None):
        """Expect the dataset to have a certain number of rows."""
        self.quality_rules.append({
            "type": "row_count",
            "min": min_rows,
            "max": max_rows,
        })
        return self

    def expect_completeness(self, min_completeness: float = 0.8):
        """Expect overall dataset completeness above threshold."""
        self.quality_rules.append({
            "type": "completeness",
            "threshold": min_completeness,
        })
        return self

    def expect_freshness(self, column: str, max_age_hours: int = 24):
        """Expect the newest date in a column to be at most ``max_age_hours`` old."""
        self.freshness_rules.append({
            "type": "freshness",
            "column": column,
            "max_age_hours": max_age_hours,
        })
        return self

    def add_custom_rule(self, name: str, check_fn_name: str, params: dict = None):
        """Record a custom named rule. It is kept for documentation and is never run."""
        self.custom_rules.append({
            "name": name,
            "check": check_fn_name,
            "params": params or {},
        })
        return self

    def to_dict(self) -> dict:
        """Serialize contract to dict."""
        return {
            "name": self.name,
            "version": self.version,
            "owner": self.owner,
            "created_at": self.created_at,
            "schema_rules": self.schema_rules,
            "quality_rules": self.quality_rules,
            "freshness_rules": self.freshness_rules,
            "custom_rules": self.custom_rules,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "DataContract":
        """Deserialize contract from dict."""
        contract = cls(data["name"], data.get("version", "1.0"), data.get("owner"))
        contract.schema_rules = data.get("schema_rules", [])
        contract.quality_rules = data.get("quality_rules", [])
        contract.freshness_rules = data.get("freshness_rules", [])
        contract.custom_rules = data.get("custom_rules", [])
        return contract


def _number(value):
    """A rule limit as a float, or None when it is not a number."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if number != number else number


def _newest_age_hours(series: pd.Series) -> float | None:
    """Age in hours of the newest date in a column, or None when no date can be read.

    A value that states its timezone is compared with the current UTC time.
    A value without one is taken as local wall time and compared with the
    local clock, so both kinds give the right age.
    """
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return None
    parsed = pd.to_datetime(series, errors="coerce", utc=True, format="mixed")
    valid = parsed.notna().to_numpy()
    if not valid.any():
        return None
    if pd.api.types.is_datetime64_any_dtype(series):
        has_zone = pd.Series(series.dt.tz is not None, index=series.index)
    else:
        has_zone = series.map(lambda v: bool(_HAS_ZONE.search(str(v))))
    wall = parsed.dt.tz_localize(None)
    now_utc = pd.Timestamp.now(tz="UTC").tz_localize(None)
    now_local = pd.Timestamp.now()
    age = (now_utc - wall).where(has_zone.to_numpy(), now_local - wall)
    return float(age[valid].min().total_seconds()) / 3600


def validate_contract(df: pd.DataFrame, contract: DataContract) -> dict:
    """Validate a DataFrame against a data contract. Returns pass/fail with details.

    ``passed`` is True only when no check failed, whatever the severity.
    """
    results = {
        "contract": contract.name,
        "version": contract.version,
        "validated_at": datetime.now().isoformat(),
        "passed": True,
        "total_checks": 0,
        "passed_checks": 0,
        "failed_checks": 0,
        "violations": [],
    }

    def ok() -> None:
        results["passed_checks"] += 1

    def fail(rule_name: str, severity: str, message: str) -> None:
        results["violations"].append({"rule": rule_name, "severity": severity, "message": message})
        results["failed_checks"] += 1
        results["passed"] = False

    def column_of(rule: dict, rule_name: str):
        """The rule's column, or None after recording why it cannot be checked."""
        col = rule.get("column")
        if col is None or col not in df.columns:
            fail(rule_name, "error", f"Column '{col}' not found")
            return None
        return col

    # Schema checks
    for rule in contract.schema_rules:
        results["total_checks"] += 1
        kind = rule.get("type")

        if kind == "expected_columns":
            expected = set(rule.get("columns") or [])
            actual = set(df.columns)
            missing = expected - actual

            if missing:
                fail("expected_columns", "error", f"Missing columns: {sorted(missing, key=str)}")
            else:
                ok()

            if rule.get("strict"):
                extra = actual - expected
                if extra:
                    results["total_checks"] += 1
                    fail("strict_schema", "warning", f"Unexpected columns: {sorted(extra, key=str)[:10]}")

        elif kind == "column_type":
            col = column_of(rule, "column_type")
            if col is None:
                continue
            expected_type = rule.get("expected_dtype")
            actual_type = str(df[col].dtype)
            type_ok = False
            if expected_type == "numeric":
                type_ok = pd.api.types.is_numeric_dtype(df[col])
            elif expected_type == "string":
                type_ok = pd.api.types.is_string_dtype(df[col]) or pd.api.types.is_object_dtype(df[col])
            elif expected_type == "datetime":
                type_ok = pd.api.types.is_datetime64_any_dtype(df[col])
            elif expected_type == "boolean":
                type_ok = pd.api.types.is_bool_dtype(df[col])

            if type_ok:
                ok()
            else:
                fail("column_type", "error", f"Column '{col}' expected {expected_type}, got {actual_type}")

        else:
            fail(str(kind), "error", f"Unknown schema rule type: {kind!r}")

    # Quality checks
    for rule in contract.quality_rules:
        results["total_checks"] += 1
        kind = rule.get("type")

        if kind == "not_null":
            col = column_of(rule, "not_null")
            if col is None:
                continue
            threshold = _number(rule.get("threshold", 1.0))
            if threshold is None:
                fail("not_null", "error", f"Threshold must be a number, got {rule.get('threshold')!r}")
                continue
            non_null_rate = 1 - float(df[col].isna().mean()) if len(df) > 0 else 0.0
            if non_null_rate >= threshold:
                ok()
            else:
                fail("not_null", "error",
                     f"Column '{col}' non-null rate {non_null_rate:.1%} < threshold {threshold:.0%}")

        elif kind == "unique":
            col = column_of(rule, "unique")
            if col is None:
                continue
            threshold = _number(rule.get("threshold", 1.0))
            if threshold is None:
                fail("unique", "error", f"Threshold must be a number, got {rule.get('threshold')!r}")
                continue
            # Blank cells are not values: two blanks are not a repeat.
            filled = df[col].dropna()
            try:
                distinct = filled.nunique()
            except TypeError:  # values that cannot be hashed, such as lists
                distinct = filled.map(str).nunique()
            unique_rate = distinct / len(filled) if len(filled) > 0 else 1.0
            if unique_rate >= threshold:
                ok()
            else:
                fail("unique", "error",
                     f"Column '{col}' unique rate {unique_rate:.1%} < threshold {threshold:.0%}")

        elif kind == "values_in":
            col = column_of(rule, "values_in")
            if col is None:
                continue
            allowed = rule.get("allowed_values") or []
            values = df[col].dropna()
            try:
                allowed_set = set(allowed)
                unexpected = [v.item() if hasattr(v, "item") else v
                              for v in pd.unique(values) if v not in allowed_set]
            except TypeError:  # values that cannot be hashed, such as lists
                allowed_text = {str(v) for v in allowed}
                unexpected = [v for v in pd.unique(values.map(str)) if v not in allowed_text]
            if not unexpected:
                ok()
            else:
                fail("values_in", "warning",
                     f"Column '{col}' has {len(unexpected)} unexpected values: {unexpected[:5]}")

        elif kind == "range":
            col = column_of(rule, "range")
            if col is None:
                continue
            low, high = rule.get("min"), rule.get("max")
            low_n, high_n = _number(low), _number(high)
            if (low is not None and low_n is None) or (high is not None and high_n is None):
                fail("range", "error", f"Range limits must be numbers, got [{low!r}, {high!r}]")
                continue
            series = df[col].dropna()
            numbers = pd.to_numeric(series, errors="coerce")
            not_numeric = int(numbers.isna().sum())
            violations_count = not_numeric
            if low_n is not None:
                violations_count += int((numbers < low_n).sum())
            if high_n is not None:
                violations_count += int((numbers > high_n).sum())
            if violations_count == 0:
                ok()
            else:
                detail = f" ({not_numeric} not a number)" if not_numeric else ""
                fail("range", "warning",
                     f"Column '{col}' has {violations_count} values outside range [{low}, {high}]{detail}")

        elif kind == "pattern":
            col = column_of(rule, "pattern")
            if col is None:
                continue
            try:
                pattern = re.compile(str(rule.get("regex")))
            except re.error as exc:
                fail("pattern", "error", f"Pattern for column '{col}' is not a valid regex: {exc}")
                continue
            values = df[col].dropna()
            non_matching = int(values.map(lambda v: pattern.match(str(v)) is None).sum()) if len(values) else 0
            if non_matching == 0:
                ok()
            else:
                fail("pattern", "warning", f"Column '{col}' has {non_matching} values not matching pattern")

        elif kind == "row_count":
            count = len(df)
            low_n, high_n = _number(rule.get("min")), _number(rule.get("max"))
            in_range = True
            if low_n is not None and count < low_n:
                in_range = False
            if high_n is not None and count > high_n:
                in_range = False
            if in_range:
                ok()
            else:
                fail("row_count", "error",
                     f"Row count {count} outside expected range [{rule.get('min')}, {rule.get('max')}]")

        elif kind == "completeness":
            threshold = _number(rule.get("threshold", 0.8))
            if threshold is None:
                fail("completeness", "error", f"Threshold must be a number, got {rule.get('threshold')!r}")
                continue
            total_cells = len(df) * len(df.columns)
            filled = total_cells - int(df.isna().sum().sum())
            completeness = filled / total_cells if total_cells > 0 else 0
            if completeness >= threshold:
                ok()
            else:
                fail("completeness", "error", f"Completeness {completeness:.1%} < threshold {threshold:.0%}")

        else:
            fail(str(kind), "error", f"Unknown quality rule type: {kind!r}")

    # Freshness checks
    for rule in contract.freshness_rules:
        results["total_checks"] += 1
        col = column_of(rule, "freshness")
        if col is None:
            continue
        max_age = _number(rule.get("max_age_hours", 24))
        if max_age is None:
            fail("freshness", "error", f"max_age_hours must be a number, got {rule.get('max_age_hours')!r}")
            continue
        age_hours = _newest_age_hours(df[col])
        if age_hours is None:
            fail("freshness", "warning", f"No valid dates in '{col}'")
        elif age_hours <= max_age:
            ok()
        else:
            fail("freshness", "warning",
                 f"Column '{col}' most recent value is {age_hours:.0f}h old (max: {rule.get('max_age_hours')}h)")

    results["pass_rate"] = round(results["passed_checks"] / results["total_checks"], 3) if results["total_checks"] > 0 else 0
    results["error_count"] = sum(1 for v in results["violations"] if v["severity"] == "error")
    results["warning_count"] = sum(1 for v in results["violations"] if v["severity"] == "warning")
    results["custom_rules_not_evaluated"] = [str(r.get("name")) for r in contract.custom_rules]
    return results


def generate_contract_from_data(df: pd.DataFrame, name: str = "auto_generated") -> DataContract:
    """Auto-generate a data contract from the current shape of a DataFrame."""
    contract = DataContract(name=name, owner="auto")

    # Schema: expect current columns
    contract.expect_columns(list(df.columns))

    # For each column, add type expectations and null thresholds
    for col in df.columns:
        non_null_rate = 1 - df[col].isna().mean()
        # Only add not-null expectation if column is mostly filled
        if non_null_rate > 0.9:
            contract.expect_not_null(col, threshold=round(non_null_rate - 0.05, 2))

        # Type expectations
        if pd.api.types.is_numeric_dtype(df[col]):
            contract.expect_column_type(col, "numeric")
            series = df[col].dropna()
            if len(series) > 0:
                contract.expect_range(col, min_val=float(series.min()), max_val=float(series.max()))
        elif pd.api.types.is_datetime64_any_dtype(df[col]):
            contract.expect_column_type(col, "datetime")

    # Row count: expect within 50% of current
    contract.expect_row_count(min_rows=max(1, len(df) // 2), max_rows=len(df) * 2)

    return contract
