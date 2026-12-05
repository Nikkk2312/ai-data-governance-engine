"""Computed columns: derived columns built from rules, patterns and simple maths.

Nothing here uses a model. Every function returns a new DataFrame. When a
column cannot be built as asked (unknown column, bad number, bad regex,
unsupported formula), the reason is put in ``df.attrs["column_error"]`` and
the part that could not be read matches nothing.
"""

from __future__ import annotations

import ast
import operator
import re

import pandas as pd

from engine import columns as cols

OPERATORS = ("equals", "contains", "greater_than", "less_than", "is_empty", "is_not_empty", "matches")

_FIELD_REF = re.compile(r"\{([^{}]+)\}")
_MATHS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
_FORMULA_HELP = "Formulas support numbers, {column} references, + - * / and brackets"

_OUTPUT_DATE_WORDS = {"updated", "modified"}
_LAST_DATE_WORDS = {
    "activity", "contacted", "contact", "seen", "login", "touch", "update", "updated",
    "modified", "engagement", "visit", "purchase", "order", "date", "at", "on",
}


class ComputedColumn:
    """Definition of a computed column."""

    def __init__(self, name: str, column_type: str, config: dict):
        self.name = name
        self.column_type = column_type  # formula, pattern, conditional, aggregate
        self.config = config

    def to_dict(self) -> dict:
        return {"name": self.name, "type": self.column_type, "config": self.config}


def _start(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.attrs.pop("column_error", None)
    return df


def _report(df: pd.DataFrame, problems: list[str]) -> None:
    if problems:
        df.attrs["column_error"] = "; ".join(problems)


class _FormulaError(ValueError):
    pass


def _evaluate_formula(df: pd.DataFrame, expression: str):
    """Work out a formula over the columns of ``df``. Raises _FormulaError when it cannot."""
    names: dict[str, str] = {}

    def placeholder(match) -> str:
        key = f"col_{len(names)}_"
        names[key] = match.group(1).strip()
        return f" {key} "

    source = _FIELD_REF.sub(placeholder, str(expression)).strip()
    missing = [field for field in names.values() if field not in df.columns]
    if missing:
        raise _FormulaError(f"Unknown column in formula: {', '.join(missing)}")
    if not source or len(source) > 500:
        raise _FormulaError(_FORMULA_HELP)

    try:
        tree = ast.parse(source, mode="eval")
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        raise _FormulaError(_FORMULA_HELP) from None

    def value_of(node):
        if isinstance(node, ast.Expression):
            return value_of(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
                and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.Name) and node.id in names:
            return pd.to_numeric(df[names[node.id]], errors="coerce").astype(float)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            operand = value_of(node.operand)
            return -operand if isinstance(node.op, ast.USub) else operand
        if isinstance(node, ast.BinOp) and type(node.op) in _MATHS:
            left, right = value_of(node.left), value_of(node.right)
            if isinstance(node.op, ast.Div):
                # Dividing by zero gives a missing value, not infinity.
                if isinstance(right, pd.Series):
                    right = right.where(right != 0)
                elif right == 0:
                    right = float("nan")
            return _MATHS[type(node.op)](left, right)
        raise _FormulaError(_FORMULA_HELP)

    return value_of(tree)


def add_formula_column(df: pd.DataFrame, name: str, expression: str) -> pd.DataFrame:
    """Add a column computed from a simple expression.

    Supports field references as {field_name}, numbers, + - * / and brackets.
    Example: "{revenue} / {employees}" computes revenue per employee, and
    "{revenue} / 1000" gives revenue in thousands.

    A blank or non-numeric input gives a blank result for that row. It is
    not read as 0. An unknown column or an unsupported formula gives an
    empty column and a reason in ``df.attrs["column_error"]``.
    """
    df = _start(df)

    try:
        result = _evaluate_formula(df, expression)
    except _FormulaError as exc:
        df[name] = None
        _report(df, [str(exc)])
        return df

    if not isinstance(result, pd.Series):
        result = pd.Series(float(result), index=df.index, dtype=float)
    df[name] = result.where(~result.isin([float("inf"), float("-inf")]))
    return df


def _condition_mask(df: pd.DataFrame, cond: dict) -> tuple[pd.Series, str | None]:
    """Rows matching one condition, and the reason when the condition cannot be read.

    A condition on a missing column, with an unknown operator, a bad number
    or a bad regex matches no row.
    """
    nothing = pd.Series(False, index=df.index)
    field = cond.get("field", "")
    op = cond.get("operator", "equals")
    value = cond.get("value", "")

    if field not in df.columns:
        return nothing, f"Column '{field}' not found"
    if op not in OPERATORS:
        return nothing, f"Unknown operator: {op!r}"

    series = df[field]
    filled = series.map(cols.is_filled)
    as_text = series.map(lambda v: cols.text(v).lower())

    if op == "is_empty":
        return ~filled, None
    if op == "is_not_empty":
        return filled, None
    if op in ("greater_than", "less_than"):
        try:
            limit = float(value)
        except (TypeError, ValueError):
            return nothing, f"Operator {op} needs a number, got {value!r}"
        numbers = pd.to_numeric(series, errors="coerce")
        return (numbers > limit if op == "greater_than" else numbers < limit).fillna(False), None

    wanted = cols.text(value).lower()
    if op == "equals":
        # A missing cell is never equal to anything. Numbers compare as numbers (5 and 5.0).
        same = as_text == wanted
        try:
            same = same | (pd.to_numeric(series, errors="coerce") == float(wanted))
        except ValueError:
            pass
        return filled & same, None
    if op == "contains":
        # Plain text, not a regex: "(" is just a bracket.
        return filled & as_text.map(lambda v: wanted in v), None

    # matches: a regex tested from the start of the value
    try:
        pattern = re.compile(str(value))
    except re.error as exc:
        return nothing, f"Not a valid regex {value!r}: {exc}"
    return filled & series.map(lambda v: pattern.match(cols.text(v)) is not None), None


def add_conditional_column(df: pd.DataFrame, name: str,
                           rules: list[dict], default=None) -> pd.DataFrame:
    """Add a column based on conditional rules (if/then logic).

    rules format: [{"condition": {"field": X, "operator": Y, "value": Z}, "result": "VALUE"}, ...]

    The first rule that matches a row wins. A rule that cannot be read is
    skipped and named in ``df.attrs["column_error"]``.
    """
    df = _start(df)
    values = [default] * len(df)
    problems = []

    # Apply rules in reverse order, so the first rule has priority
    for position, rule in reversed(list(enumerate(rules or []))):
        mask, problem = _condition_mask(df, rule.get("condition", {}) or {})
        if problem:
            problems.append(f"rule {position + 1}: {problem}")
            continue
        result = rule.get("result")
        for row in mask.to_numpy(dtype=bool).nonzero()[0]:
            values[row] = result

    # Built as an object column, so text results and a number default can share it.
    df[name] = pd.Series(values, index=df.index, dtype=object).infer_objects()
    _report(df, list(reversed(problems)))
    return df


def add_pattern_column(df: pd.DataFrame, name: str, source_field: str,
                       patterns: dict[str, str]) -> pd.DataFrame:
    """Add a column by matching regex patterns against a source field.

    patterns format: {"Technology": r"tech|software|saas", "Finance": r"bank|financ|insur"}

    The first pattern that matches wins, the rest get "Other". A pattern
    that is not a valid regex is skipped and reported.
    """
    df = _start(df)
    if source_field not in df.columns:
        df[name] = None
        _report(df, [f"Column '{source_field}' not found"])
        return df

    labels = pd.Series(["Other"] * len(df), index=df.index, dtype=object)
    source = df[source_field].map(cols.text)
    problems = []

    for label, pattern in (patterns or {}).items():
        try:
            compiled = re.compile(str(pattern), re.IGNORECASE)
        except re.error as exc:
            problems.append(f"pattern for {label!r} is not a valid regex: {exc}")
            continue
        mask = source.map(lambda v: compiled.search(v) is not None).to_numpy(dtype=bool)
        labels[mask & (labels == "Other").to_numpy()] = label

    df[name] = labels.infer_objects()
    _report(df, problems)
    return df


def _limit(value, fallback: float) -> float | None:
    if value is None:
        return fallback
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def add_bucket_column(df: pd.DataFrame, name: str, source_field: str,
                      buckets: list[dict]) -> pd.DataFrame:
    """Add a column that buckets numeric values.

    buckets format: [{"min": 0, "max": 50, "label": "Small"}, {"min": 51, "max": 500, "label": "Mid"}, ...]

    A value in no bucket, or a blank, gets "Unknown". When buckets overlap
    the later one wins.
    """
    df = _start(df)
    if source_field not in df.columns:
        df[name] = None
        _report(df, [f"Column '{source_field}' not found"])
        return df

    values = pd.to_numeric(df[source_field], errors="coerce")
    labels = pd.Series(["Unknown"] * len(df), index=df.index, dtype=object)
    problems = []

    for position, bucket in enumerate(buckets or []):
        min_val = _limit(bucket.get("min"), float("-inf"))
        max_val = _limit(bucket.get("max"), float("inf"))
        if min_val is None or max_val is None:
            problems.append(f"bucket {position + 1}: min and max must be numbers")
            continue
        label = bucket.get("label", f"{bucket.get('min', min_val)}-{bucket.get('max', max_val)}")
        mask = ((values >= min_val) & (values <= max_val)).to_numpy(dtype=bool)
        labels[mask] = label

    df[name] = labels.infer_objects()
    _report(df, problems)
    return df


def add_completeness_column(df: pd.DataFrame, name: str = "row_completeness",
                            fields: list[str] = None) -> pd.DataFrame:
    """Add a column showing what % of fields are filled for each row.

    The output column itself is never counted, so a second run gives the
    same numbers. Text that is only spaces counts as not filled.
    """
    df = _start(df)
    check_fields = fields or list(df.columns)
    valid_fields = [f for f in check_fields if f in df.columns and f != name]

    if not valid_fields:
        df[name] = 0.0
        return df

    filled = pd.Series(0, index=df.index, dtype=int)
    for field in dict.fromkeys(valid_fields):
        column = df[field]
        present = column.notna()
        if cols.is_text_column(column):
            present &= column.map(cols.is_filled)
        filled += present.astype(int)
    df[name] = (filled / len(dict.fromkeys(valid_fields)) * 100).round(1)
    return df


def _name_words(col) -> list[str]:
    return re.findall(r"[a-z0-9]+", str(col).lower())


def _find_update_date_column(df: pd.DataFrame):
    """The column that says when a record was last touched, or None.

    Names are read word by word: "updated_at" and "last_activity" qualify,
    "last_name" does not.
    """
    by_name = {str(c).lower(): c for c in reversed(list(df.columns))}
    for wanted in ("last_modified", "last_modified_date", "lastmodifieddate", "updated_at", "modified_at",
                   "last_updated", "last_activity", "last_activity_date", "last_contacted"):
        if wanted in by_name:
            return by_name[wanted]
    for col in df.columns:
        words = _name_words(col)
        if "name" in words or pd.api.types.is_numeric_dtype(df[col]):
            continue
        dated = bool(set(words) & _OUTPUT_DATE_WORDS) or (
            len(words) >= 2 and words[0] == "last" and bool(set(words[1:]) & _LAST_DATE_WORDS)
        )
        if dated:
            return col
    return None


def add_recency_column(df: pd.DataFrame, name: str = "days_since_update",
                       date_field: str = None) -> pd.DataFrame:
    """Add a column showing days since a date field.

    Dates with or without a timezone are read. A value that is not a date
    gives a blank. With no date column the new column is empty and the
    reason is reported.
    """
    df = _start(df)

    if date_field is None:
        date_field = _find_update_date_column(df)

    if not date_field or date_field not in df.columns:
        df[name] = None
        _report(df, ["No date column found" if not date_field else f"Column '{date_field}' not found"])
        return df

    dates = cols.parse_dates(df[date_field])
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    df[name] = (now - dates).dt.days
    return df


def add_engagement_score(df: pd.DataFrame, name: str = "engagement_score",
                         signals: dict = None) -> pd.DataFrame:
    """Add a composite engagement score from multiple signal fields.

    signals format: {"email_opens": 2, "page_views": 1, "form_submits": 5}
    (field: weight)

    The score is relative to this data: the row with the highest weighted
    sum gets 100. Without ``signals``, number columns whose name mentions
    opens, clicks, views, visits or submits are used with weight 1.
    """
    df = _start(df)

    if signals is None:
        # Auto-detect engagement fields: counts only, never dates or text
        signals = {}
        for col in df.columns:
            if col == name or not pd.api.types.is_numeric_dtype(df[col]):
                continue
            if any(k in str(col).lower() for k in ["open", "click", "view", "visit", "submit"]):
                signals[col] = 1

    if not signals:
        df[name] = 0
        return df

    score = pd.Series(0.0, index=df.index)
    problems = []
    for field, weight in signals.items():
        if field not in df.columns:
            problems.append(f"Column '{field}' not found")
            continue
        try:
            weight = float(weight)
        except (TypeError, ValueError):
            problems.append(f"Weight for '{field}' must be a number")
            continue
        values = pd.to_numeric(df[field], errors="coerce").fillna(0)
        score += values * weight

    # Normalize to 0-100
    max_score = score.max()
    if max_score > 0:
        score = (score / max_score * 100).round(1)

    df[name] = score
    _report(df, problems)
    return df
