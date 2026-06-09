"""Multi-format export — CSV, JSON, Parquet, SQL, HubSpot-ready, Salesforce-ready."""

from __future__ import annotations

import json
from datetime import datetime
from io import StringIO

import pandas as pd


def export_csv(df: pd.DataFrame, include_index: bool = False) -> str:
    """Export as CSV string."""
    return df.to_csv(index=include_index)


def export_json(df: pd.DataFrame, orient: str = "records") -> str:
    """Export as JSON string."""
    return df.to_json(orient=orient, default_handler=str, indent=2)


def export_jsonl(df: pd.DataFrame) -> str:
    """Export as JSON Lines (one JSON object per line)."""
    lines = []
    for _, row in df.iterrows():
        record = {}
        for k, v in row.items():
            if pd.isna(v):
                record[k] = None
            else:
                record[k] = v
        lines.append(json.dumps(record, default=str))
    return "\n".join(lines)


def export_sql_inserts(df: pd.DataFrame, table_name: str = "leads") -> str:
    """Export as SQL INSERT statements."""
    statements = []
    columns = ", ".join(f'"{c}"' for c in df.columns)

    for _, row in df.iterrows():
        values = []
        for v in row:
            if pd.isna(v):
                values.append("NULL")
            elif isinstance(v, (int, float)):
                values.append(str(v))
            else:
                escaped = str(v).replace("'", "''")
                values.append(f"'{escaped}'")
        values_str = ", ".join(values)
        statements.append(f"INSERT INTO {table_name} ({columns}) VALUES ({values_str});")

    return "\n".join(statements)


def export_hubspot_ready(df: pd.DataFrame) -> list[dict]:
    """Export in HubSpot-compatible format (contacts)."""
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
    for _, row in df.iterrows():
        properties = []
        for src, dst in field_mapping.items():
            # Try exact match and common variations
            value = None
            for col in df.columns:
                if col.lower().replace("_", "") == src.replace("_", ""):
                    value = row[col]
                    break
                if src in col.lower():
                    value = row[col]
                    break

            if value is not None and not (isinstance(value, float) and pd.isna(value)):
                properties.append({"property": dst, "value": str(value)})

        if properties:
            records.append({"properties": properties})

    return records


def export_salesforce_ready(df: pd.DataFrame, object_type: str = "Lead") -> list[dict]:
    """Export in Salesforce-compatible format."""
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
    for _, row in df.iterrows():
        record = {"attributes": {"type": object_type}}
        for src, dst in lead_mapping.items():
            for col in df.columns:
                if src in col.lower():
                    value = row[col]
                    if value is not None and not (isinstance(value, float) and pd.isna(value)):
                        record[dst] = str(value)
                    break

        if len(record) > 1:  # has more than just attributes
            records.append(record)

    return records


def export_webhook_payload(df: pd.DataFrame, webhook_config: dict = None) -> list[dict]:
    """Export as webhook-ready payloads (one per record)."""
    config = webhook_config or {}
    include_fields = config.get("fields")
    batch_size = config.get("batch_size", 1)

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
    return {
        "total_records": len(df),
        "total_columns": len(df.columns),
        "columns": list(df.columns),
        "memory_mb": round(df.memory_usage(deep=True).sum() / 1024 / 1024, 2),
        "available_formats": ["csv", "json", "jsonl", "sql", "hubspot", "salesforce", "webhook"],
        "null_fields": {col: int(df[col].isna().sum()) for col in df.columns if df[col].isna().any()},
    }
