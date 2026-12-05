"""Export a data frame as text or records: CSV, JSON, JSON Lines, SQL INSERT
statements, HubSpot-style and Salesforce-style records, and webhook payloads.

Everything is returned to the caller. Nothing is sent anywhere and no file
is written.
"""

from __future__ import annotations

import json
import math
import re
from datetime import datetime
from numbers import Number

import pandas as pd

from engine import columns as cols

# Other column names read for an export field, checked after the exact name.
_ALIASES = {
    "first_name": ("given_name", "first"),
    "last_name": ("surname", "family_name", "last"),
    "city": ("mailing_city", "billing_city", "town"),
    "state": ("mailing_state", "billing_state", "state_province", "province"),
    "country": ("mailing_country", "billing_country"),
    "industry": ("company_industry", "sector"),
    "employee_count": ("employees", "num_employees", "number_of_employees", "headcount"),
    "linkedin_url": ("linkedin", "linkedin_profile", "linkedin_profile_url", "person_linkedin_url"),
}


def _is_missing(value) -> bool:
    """True for None, NaN, NaT and pd.NA. Lists and other containers are never missing."""
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _plain(value):
    """A cell as a plain Python value: numpy numbers become int, float or bool."""
    if _is_missing(value):
        return None
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        try:
            value = value.item()
        except (TypeError, ValueError):
            return value
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _cell_text(value) -> str:
    """A filled cell as text. Whole numbers stored as floats lose the ".0"."""
    value = _plain(value)
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def _quote_identifier(name) -> str:
    """One SQL identifier in double quotes, with any double quote inside doubled."""
    return '"' + str(name).replace('"', '""') + '"'


def _quote_table(table_name) -> str:
    """A table name, or schema.table, with each part quoted."""
    parts = [part.strip() for part in str(table_name or "").split(".")]
    parts = [part for part in parts if part] or ["leads"]
    return ".".join(_quote_identifier(part) for part in parts)


def _sql_value(value) -> str:
    value = _plain(value)
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, Number):
        return str(value)
    escaped = str(value).replace("'", "''")
    return f"'{escaped}'"


def export_csv(df: pd.DataFrame, include_index: bool = False) -> str:
    """Export as CSV string."""
    return df.to_csv(index=include_index)


def export_json(df: pd.DataFrame, orient: str = "records") -> str:
    """Export as JSON string."""
    return df.to_json(orient=orient, default_handler=str, indent=2)


def export_jsonl(df: pd.DataFrame) -> str:
    """Export as JSON Lines (one JSON object per line). Numbers stay numbers, blanks are null."""
    names = [str(c) for c in df.columns]
    lines = []
    for row in df.itertuples(index=False, name=None):
        record = {name: _plain(value) for name, value in zip(names, row)}
        lines.append(json.dumps(record, default=str))
    return "\n".join(lines)


def export_sql_inserts(df: pd.DataFrame, table_name: str = "leads") -> str:
    """Export as SQL INSERT statements.

    Table and column names are written as quoted identifiers (double quotes,
    as in standard SQL), so a name can never end the statement or add a
    second one. ``schema.table`` is quoted part by part. Text values are in
    single quotes with any single quote doubled.
    """
    statements = []
    table = _quote_table(table_name)
    columns = ", ".join(_quote_identifier(c) for c in df.columns)

    for row in df.itertuples(index=False, name=None):
        values_str = ", ".join(_sql_value(v) for v in row)
        statements.append(f"INSERT INTO {table} ({columns}) VALUES ({values_str});")

    return "\n".join(statements)


def _key(name) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def _resolve_column(df: pd.DataFrame, field: str):
    """The one column that holds an export field, or None.

    The exact name wins (case, spaces and underscores ignored), so with
    [company_size, company] the field "company" reads "company". After that
    the engine's own column finders and a short alias list are used. A name
    that only contains the field as part of a longer word is never taken.
    """
    by_key = {}
    for col in df.columns:
        by_key.setdefault(_key(col), col)

    if _key(field) in by_key:
        return by_key[_key(field)]

    finders = {
        "email": cols.email_columns,
        "company": cols.company_columns,
        "phone": cols.phone_columns,
        "website": cols.website_columns,
        "country": cols.country_columns,
    }
    if field in finders:
        found = finders[field](df)
        if found:
            return found[0]
    if field == "title":
        found = cols.title_column(df)
        if found is not None:
            return found

    for alias in _ALIASES.get(field, ()):
        if _key(alias) in by_key:
            return by_key[_key(alias)]
    return None


def _mapped_records(df: pd.DataFrame, field_mapping: dict) -> list[list[tuple[str, str]]]:
    """For each row, the (destination field, text value) pairs that have a value."""
    resolved = []
    for src, dst in field_mapping.items():
        col = _resolve_column(df, src)
        if col is not None:
            values = df[col]
            if isinstance(values, pd.DataFrame):  # repeated column name: take the first
                values = values.iloc[:, 0]
            resolved.append((dst, values.tolist()))

    rows = []
    for position in range(len(df)):
        pairs = []
        for dst, values in resolved:
            value = values[position]
            if cols.is_filled(value):
                pairs.append((dst, _cell_text(value)))
        rows.append(pairs)
    return rows


def export_hubspot_ready(df: pd.DataFrame) -> list[dict]:
    """Export as HubSpot-style contact records (a list of property/value pairs per row).

    This only builds the records. Nothing is sent to HubSpot.
    """
    field_mapping = {
        "email": "email",
        "first_name": "firstname",
        "last_name": "lastname",
        "company": "company",
        "title": "jobtitle",
        "phone": "phone",
        "website": "website",
        "city": "city",
        "state": "state",
        "country": "country",
        "industry": "industry",
        "employee_count": "numberofemployees",
        "linkedin_url": "hs_linkedinid",
    }

    records = []
    for pairs in _mapped_records(df, field_mapping):
        properties = [{"property": dst, "value": value} for dst, value in pairs]
        if properties:
            records.append({"properties": properties})

    return records


def export_salesforce_ready(df: pd.DataFrame, object_type: str = "Lead") -> list[dict]:
    """Export as Salesforce-style records. Nothing is sent to Salesforce."""
    lead_mapping = {
        "email": "Email",
        "first_name": "FirstName",
        "last_name": "LastName",
        "company": "Company",
        "title": "Title",
        "phone": "Phone",
        "website": "Website",
        "city": "City",
        "state": "State",
        "country": "Country",
        "industry": "Industry",
        "employee_count": "NumberOfEmployees",
        "description": "Description",
        "lead_source": "LeadSource",
    }

    records = []
    for pairs in _mapped_records(df, lead_mapping):
        if not pairs:
            continue  # nothing but the attributes
        record = {"attributes": {"type": object_type}}
        record.update(pairs)
        records.append(record)

    return records


def export_webhook_payload(df: pd.DataFrame, webhook_config: dict = None) -> list[dict]:
    """Build webhook payloads (one per record, or one per batch). Nothing is sent.

    ``batch_size`` below 1, or not a whole number, is read as 1.
    """
    config = webhook_config or {}
    include_fields = config.get("fields")
    try:
        batch_size = int(config.get("batch_size", 1))
    except (TypeError, ValueError):
        batch_size = 1
    batch_size = max(batch_size, 1)

    records = json.loads(df.to_json(orient="records", default_handler=str))

    if include_fields:
        records = [{k: v for k, v in r.items() if k in include_fields} for r in records]

    # Wrap in payload format
    payloads = []
    for i in range(0, len(records), batch_size):
        batch = records[i:i + batch_size]
        payloads.append({
            "event": "data_export",
            "timestamp": datetime.now().isoformat(),
            "batch_index": i // batch_size,
            "records": batch if batch_size > 1 else batch[0],
        })

    return payloads


def get_export_summary(df: pd.DataFrame) -> dict:
    """Get a summary of what will be exported."""
    null_counts = df.isna().sum()
    return {
        "total_records": len(df),
        "total_columns": len(df.columns),
        "columns": list(df.columns),
        "memory_mb": round(float(df.memory_usage(deep=True).sum()) / 1024 / 1024, 2),
        "available_formats": ["csv", "json", "jsonl", "sql", "hubspot", "salesforce", "webhook"],
        "null_fields": {col: int(count) for col, count in null_counts.items() if count > 0},
    }
