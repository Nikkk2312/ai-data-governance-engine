"""Bulk field operations: conditional updates, clearing and text transforms.

Every function returns ``(DataFrame, records_affected)``. When a condition or
an operation cannot be understood (missing column, unknown operator, a number
that is not a number) nothing is changed, ``records_affected`` is 0 and the
reason is stored on the returned frame as ``df.attrs["bulk_error"]``. Call
``condition_error`` to check a condition before running it.
"""

from __future__ import annotations

import math
import re

import pandas as pd

OPERATORS = (
    "equals", "not_equals", "contains", "not_contains", "starts_with",
    "is_empty", "is_not_empty", "greater_than", "less_than",
)

TRANSFORMS = (
    "uppercase", "lowercase", "trim", "title_case", "prefix", "suffix", "replace",
    "regex_replace", "strip_special", "extract_numbers", "truncate",
)

_ERROR_KEY = "bulk_error"


def condition_error(df: pd.DataFrame, condition: dict = None) -> str | None:
    """Explain why a condition cannot be applied, or return None when it is fine."""
    if not condition:
        return None
    field = condition.get("field", "")
    operator = condition.get("operator", "equals")
    if field not in df.columns:
        return f"Condition field '{field}' is not a column"
    if operator not in OPERATORS:
        return f"Unknown operator '{operator}'. Use one of: {', '.join(OPERATORS)}"
    if operator in ("greater_than", "less_than"):
        try:
            float(condition.get("value", ""))
        except (TypeError, ValueError):
            return f"Operator '{operator}' needs a number, got {condition.get('value')!r}"
    return None


def _set_error(df: pd.DataFrame, message: str | None) -> None:
    """Record (or clear) the reason the last bulk call changed nothing."""
    if message:
        df.attrs[_ERROR_KEY] = message
    else:
        df.attrs.pop(_ERROR_KEY, None)


def _as_text(col: pd.Series) -> pd.Series:
    """Cells as text for comparing. Missing cells become an empty string, never "nan"."""
    out = col.astype(object).where(col.notna(), "")
    return out.map(lambda v: v if isinstance(v, str) else _plain(v))


def _plain(value) -> str:
    """Text for one cell. Whole floats lose the trailing ".0" (5.0 reads as "5")."""
    if isinstance(value, float) and math.isfinite(value) and value == int(value):
        return str(int(value))
    return str(value)


def _tidy(series: pd.Series) -> pd.Series:
    """Give an object column its natural type back (text stays a text column)."""
    return series.infer_objects()


def _assign(df: pd.DataFrame, mask: pd.Series, field: str, value) -> None:
    """Write ``value`` where ``mask`` is True, widening the column type when needed."""
    try:
        df.loc[mask, field] = value
    except (TypeError, ValueError):
        # pandas 3 refuses text in a number column (and numbers in a text column).
        df[field] = df[field].astype(object)
        df.loc[mask, field] = value


def bulk_update(df: pd.DataFrame, field: str, value,
                condition: dict = None) -> tuple[pd.DataFrame, int]:
    """Set a field to a value, optionally filtered by condition.

    condition format: {"field": "status", "operator": "equals", "value": "inactive"}
    A condition that cannot be applied matches no rows (see module docstring).
    """
    df = df.copy()
    error = condition_error(df, condition)
    _set_error(df, error)
    if error:
        return df, 0
    mask = _build_mask(df, condition)
    affected = int(mask.sum())
    _assign(df, mask, field, value)
    return df, affected


def bulk_clear(df: pd.DataFrame, fields: list[str],
               condition: dict = None) -> tuple[pd.DataFrame, int]:
    """Clear (set to missing) the given fields, optionally filtered by condition.

    A field that is not a column is skipped and named in ``df.attrs["bulk_error"]``.
    When none of the fields is a column nothing is cleared and 0 is returned.
    """
    df = df.copy()
    if isinstance(fields, str):
        fields = [fields]
    fields = list(fields or [])
    error = condition_error(df, condition)
    _set_error(df, error)
    if error:
        return df, 0
    known = [field for field in fields if field in df.columns]
    unknown = [str(field) for field in fields if field not in df.columns]
    if not known:
        _set_error(df, "No field to clear was given" if not fields
                   else f"Not a column: {', '.join(unknown)}")
        return df, 0
    mask = _build_mask(df, condition)
    affected = int(mask.sum())
    for field in known:
        _assign(df, mask, field, None)
    if unknown:
        _set_error(df, f"Skipped, not a column: {', '.join(unknown)}")
    return df, affected


def _extract_number_text(value: str) -> str | None:
    """Digits of a cell, keeping a decimal point between digits and a leading minus.

    "$1,234.50" gives "1234.50", "-5" gives "-5", "(415) 555-0123" gives
    "4155550123". A cell with no digit gives None.
    """
    first = re.search(r"\d", value)
    if not first:
        return None
    lead = value[:first.start()]
    negative = lead.endswith("-") and not re.search(r"[A-Za-z0-9]", lead)
    body = re.sub(r"[^\d.]", "", value[first.start():])
    body = re.sub(r"\.(?!\d)", "", body)  # drop a dot that no digit follows
    return ("-" if negative else "") + body


def bulk_transform(df: pd.DataFrame, field: str, operation: str,
                   params: dict = None) -> tuple[pd.DataFrame, int]:
    """Apply a text transformation to every filled cell of a field.

    Operations: uppercase, lowercase, trim, title_case, prefix, suffix, replace,
                regex_replace, strip_special, extract_numbers, truncate

    An unknown operation or a bad regex changes nothing and is reported in
    ``df.attrs["bulk_error"]``. The result column holds text.
    """
    df = df.copy()
    params = params or {}
    _set_error(df, None)

    if field not in df.columns:
        _set_error(df, f"Field '{field}' is not a column")
        return df, 0
    if operation not in TRANSFORMS:
        _set_error(df, f"Unknown operation '{operation}'. Use one of: {', '.join(TRANSFORMS)}")
        return df, 0

    non_null = df[field].notna()
    affected = int(non_null.sum())
    values = _as_text(df.loc[non_null, field])

    try:
        if operation == "uppercase":
            values = values.str.upper()
        elif operation == "lowercase":
            values = values.str.lower()
        elif operation == "trim":
            values = values.str.strip()
        elif operation == "title_case":
            values = values.str.title()
        elif operation == "prefix":
            values = str(params.get("text", "")) + values
        elif operation == "suffix":
            values = values + str(params.get("text", ""))
        elif operation == "replace":
            values = values.str.replace(str(params.get("find", "")), str(params.get("replace", "")), regex=False)
        elif operation == "regex_replace":
            pattern = re.compile(str(params.get("pattern", "")))
            replace_with = str(params.get("replace", ""))
            values = values.map(lambda v: pattern.sub(replace_with, v))
        elif operation == "strip_special":
            values = values.str.replace(r"[^a-zA-Z0-9\s@._\-]", "", regex=True)
        elif operation == "extract_numbers":
            values = values.map(_extract_number_text)
        elif operation == "truncate":
            values = values.str[:int(params.get("max_length", 100))]
    except (re.error, TypeError, ValueError) as exc:
        _set_error(df, f"Operation '{operation}' failed: {exc}")
        return df, 0

    result = df[field].astype(object)
    result.loc[non_null] = values.astype(object)
    df[field] = _tidy(result)
    return df, affected


def bulk_copy(df: pd.DataFrame, source_field: str, target_field: str,
              overwrite: bool = False) -> tuple[pd.DataFrame, int]:
    """Copy values from one field to another."""
    df = df.copy()
    if source_field not in df.columns:
        _set_error(df, f"Field '{source_field}' is not a column")
        return df, 0
    _set_error(df, None)

    if overwrite or target_field not in df.columns:
        df[target_field] = df[source_field]
        return df, int(df[source_field].notna().sum())

    # Only copy where target is empty
    mask = df[target_field].isna() & df[source_field].notna()
    if mask.any():
        try:
            df.loc[mask, target_field] = df.loc[mask, source_field]
        except (TypeError, ValueError):
            df[target_field] = df[target_field].astype(object)
            df.loc[mask, target_field] = df.loc[mask, source_field].astype(object)
    return df, int(mask.sum())


def bulk_split(df: pd.DataFrame, field: str, delimiter: str = " ",
               new_fields: list[str] = None) -> tuple[pd.DataFrame, int]:
    """Split a field into new fields on a literal delimiter.

    Missing cells stay missing in every new field. The last new field takes
    whatever is left, so nothing is dropped: "Mary Ann Smith" into
    ["first", "last"] gives "Mary" and "Ann Smith". Without ``new_fields`` up
    to five ``<field>_part_N`` columns are made.
    """
    df = df.copy()
    if field not in df.columns:
        _set_error(df, f"Field '{field}' is not a column")
        return df, 0
    _set_error(df, None)

    filled = df[field].notna()
    affected = int(filled.sum())
    names = list(new_fields) if new_fields else None
    max_parts = len(names) if names else 5
    delimiter = str(delimiter) if delimiter not in (None, "") else " "

    pieces = _as_text(df.loc[filled, field]).map(lambda v: v.split(delimiter, max_parts - 1))
    width = max((len(p) for p in pieces), default=0)
    if not names:
        names = [f"{field}_part_{i + 1}" for i in range(min(width, 5))]

    for i, name in enumerate(names):
        column = pd.Series([None] * len(df), index=df.index, dtype=object)
        column.loc[filled] = pieces.map(lambda p, i=i: p[i] if i < len(p) else None).astype(object)
        df[name] = _tidy(column)

    return df, affected


def bulk_merge_fields(df: pd.DataFrame, fields: list[str], target: str,
                      separator: str = " ") -> tuple[pd.DataFrame, int]:
    """Merge multiple fields into one."""
    df = df.copy()
    valid_fields = [f for f in fields if f in df.columns]
    if not valid_fields:
        _set_error(df, "None of the fields to merge is a column")
        return df, 0
    _set_error(df, None)

    df[target] = df[valid_fields].apply(
        lambda row: separator.join(_plain(v) for v in row if pd.notna(v) and str(v).strip()),
        axis=1
    )
    return df, int(df[target].astype(str).str.strip().ne("").sum())


def conditional_fill(df: pd.DataFrame, field: str,
                     rules: list[dict]) -> tuple[pd.DataFrame, int]:
    """Fill the empty cells of a field based on conditional rules.

    rules format: [{"condition": {...}, "value": "X"}, ...]
    A rule whose condition cannot be applied fills nothing.
    """
    df = df.copy()
    total_affected = 0
    errors = []
    if field not in df.columns:
        df[field] = pd.Series([None] * len(df), index=df.index, dtype=object)

    for rule in rules:
        condition = rule.get("condition", {})
        error = condition_error(df, condition)
        if error:
            errors.append(error)
            continue
        mask = _build_mask(df, condition) & df[field].isna()
        total_affected += int(mask.sum())
        _assign(df, mask, field, rule.get("value"))

    _set_error(df, "; ".join(errors) if errors else None)
    return df, total_affected


def _build_mask(df: pd.DataFrame, condition: dict = None) -> pd.Series:
    """Build a boolean mask from a condition dict.

    No condition means every row. A condition that cannot be applied (missing
    column, unknown operator, bad number) means no row at all.
    """
    if not condition:
        return pd.Series(True, index=df.index)
    if condition_error(df, condition):
        return pd.Series(False, index=df.index)

    col = df[condition.get("field", "")]
    operator = condition.get("operator", "equals")
    value = condition.get("value", "")
    filled = col.notna()
    cells = _as_text(col)
    wanted = _plain(value).lower() if value is not None else ""

    if operator in ("equals", "not_equals"):
        same = filled & (cells.str.strip().str.lower() == wanted.strip())
        try:
            # "5", 5 and 5.0 are the same number
            same = same | (pd.to_numeric(col, errors="coerce") == float(value)).fillna(False)
        except (TypeError, ValueError):
            pass
        return same if operator == "equals" else ~same
    if operator in ("contains", "not_contains"):
        hit = filled & cells.str.lower().str.contains(wanted, regex=False)
        return hit if operator == "contains" else ~hit
    if operator == "starts_with":
        # Case-sensitive, as it has always been.
        return filled & cells.str.startswith(_plain(value) if value is not None else "")
    if operator == "is_empty":
        return ~filled | (cells.str.strip() == "")
    if operator == "is_not_empty":
        return filled & (cells.str.strip() != "")
    numbers = pd.to_numeric(col, errors="coerce")
    if operator == "greater_than":
        return (numbers > float(value)).fillna(False)
    return (numbers < float(value)).fillna(False)
