"""Auto-generated data documentation — describe datasets, columns, and lineage."""

from __future__ import annotations

from datetime import datetime

import pandas as pd


def generate_dataset_documentation(df: pd.DataFrame, name: str = "dataset") -> dict:
    """Generate comprehensive documentation for a dataset."""
    doc = {
        "name": name,
        "generated_at": datetime.now().isoformat(),
        "overview": _generate_overview(df),
        "columns": _document_columns(df),
        "quality_summary": _quality_summary(df),
        "relationships": _detect_relationships(df),
        "usage_notes": _generate_usage_notes(df),
    }
    return doc


def _generate_overview(df: pd.DataFrame) -> dict:
    """Generate dataset overview."""
    return {
        "description": f"Dataset with {len(df)} records and {len(df.columns)} fields",
        "row_count": len(df),
        "column_count": len(df.columns),
        "memory_mb": round(df.memory_usage(deep=True).sum() / 1024 / 1024, 2),
        "completeness": round(1 - df.isna().sum().sum() / (len(df) * len(df.columns)), 3) if len(df) > 0 else 0,
        "duplicate_rows": int(df.duplicated().sum()),
        "column_types": {str(k): int(v) for k, v in df.dtypes.value_counts().items()},
    }


def _document_columns(df: pd.DataFrame) -> list[dict]:
    """Document each column with stats and inferred semantics."""
    columns = []

    for col in df.columns:
        series = df[col]
        doc = {
            "name": col,
            "dtype": str(series.dtype),
            "null_count": int(series.isna().sum()),
            "null_rate": round(float(series.isna().mean()), 3),
            "unique_count": int(series.nunique()),
            "semantic_type": _infer_semantic_type(col, series),
            "description": _generate_column_description(col, series),
        }

        # Add sample values
        non_null = series.dropna()
        if len(non_null) > 0:
            doc["sample_values"] = [str(v) for v in non_null.head(3).tolist()]

        # Numeric stats
        if pd.api.types.is_numeric_dtype(series):
            numeric = series.dropna()
            if len(numeric) > 0:
                doc["stats"] = {
                    "min": round(float(numeric.min()), 2),
                    "max": round(float(numeric.max()), 2),
                    "mean": round(float(numeric.mean()), 2),
                    "median": round(float(numeric.median()), 2),
                }

        # String stats
        elif pd.api.types.is_object_dtype(series):
            str_vals = non_null.astype(str)
            if len(str_vals) > 0:
                doc["stats"] = {
                    "avg_length": round(float(str_vals.str.len().mean()), 1),
                    "max_length": int(str_vals.str.len().max()),
                    "top_value": str(series.value_counts().index[0]) if series.value_counts().any() else None,
                }

        columns.append(doc)

    return columns


def _infer_semantic_type(col_name: str, series: pd.Series) -> str:
    """Infer the semantic type of a column."""
    name = col_name.lower()

    if "email" in name:
        return "email_address"
    elif "phone" in name or "tel" in name or "mobile" in name:
        return "phone_number"
    elif "url" in name or "link" in name or "website" in name:
        return "url"
    elif "linkedin" in name:
        return "social_profile"
    elif "name" in name and ("first" in name or "last" in name or "full" in name):
        return "person_name"
    elif "company" in name or "org" in name:
        return "organization"
    elif "title" in name or "role" in name or "position" in name:
        return "job_title"
    elif "industry" in name or "sector" in name:
        return "industry"
    elif "country" in name or "nation" in name:
        return "geography"
    elif "state" in name or "province" in name or "region" in name:
        return "geography"
    elif "city" in name or "town" in name:
        return "geography"
    elif "date" in name or "time" in name or "created" in name or "updated" in name:
        return "timestamp"
    elif "score" in name or "rating" in name:
        return "metric"
    elif "id" in name or "key" in name:
        return "identifier"
    elif "revenue" in name or "amount" in name or "price" in name:
        return "currency"
    elif "count" in name or "number" in name or "employee" in name:
        return "count"
    elif "tier" in name or "level" in name or "grade" in name:
        return "category"
    elif pd.api.types.is_bool_dtype(series):
        return "boolean_flag"
    elif pd.api.types.is_numeric_dtype(series):
        return "numeric"
    else:
        return "text"


def _generate_column_description(col_name: str, series: pd.Series) -> str:
    """Generate a human-readable description for a column."""
    sem_type = _infer_semantic_type(col_name, series)
    unique_rate = series.nunique() / len(series) if len(series) > 0 else 0
    null_rate = series.isna().mean()

    parts = []

    if sem_type == "email_address":
        parts.append("Contact email address")
    elif sem_type == "phone_number":
        parts.append("Phone/mobile number")
    elif sem_type == "person_name":
        parts.append("Person's name")
    elif sem_type == "organization":
        parts.append("Company/organization name")
    elif sem_type == "job_title":
        parts.append("Job title or role")
    elif sem_type == "metric":
        parts.append("Numeric score or rating")
    elif sem_type == "identifier":
        parts.append("Unique identifier")
    elif sem_type == "timestamp":
        parts.append("Date/time value")
    else:
        parts.append(f"Field: {col_name.replace('_', ' ').title()}")

    if null_rate > 0.5:
        parts.append(f"(mostly empty: {null_rate:.0%} null)")
    elif null_rate > 0:
        parts.append(f"({null_rate:.0%} null)")

    if unique_rate > 0.95:
        parts.append("— nearly all unique values")
    elif unique_rate < 0.01 and len(series) > 10:
        parts.append("— low cardinality (few distinct values)")

    return ". ".join(parts)


def _quality_summary(df: pd.DataFrame) -> dict:
    """Generate quality summary."""
    total_cells = len(df) * len(df.columns)
    missing = int(df.isna().sum().sum())

    return {
        "total_cells": total_cells,
        "missing_cells": missing,
        "completeness_rate": round(1 - missing / total_cells, 3) if total_cells > 0 else 0,
        "columns_fully_populated": int(sum(1 for c in df.columns if df[c].isna().sum() == 0)),
        "columns_mostly_empty": int(sum(1 for c in df.columns if df[c].isna().mean() > 0.5)),
        "duplicate_rows": int(df.duplicated().sum()),
    }


def _detect_relationships(df: pd.DataFrame) -> list[dict]:
    """Detect likely relationships between columns."""
    relationships = []

    # Email ↔ Domain
    email_cols = [c for c in df.columns if "email" in c.lower()]
    domain_cols = [c for c in df.columns if "domain" in c.lower()]
    if email_cols and domain_cols:
        relationships.append({
            "type": "derived_from",
            "source": email_cols[0],
            "target": domain_cols[0],
            "description": "Domain is extracted from email address",
        })

    # Name ↔ First + Last
    full_name_cols = [c for c in df.columns if "full" in c.lower() and "name" in c.lower()]
    first_name_cols = [c for c in df.columns if "first" in c.lower() and "name" in c.lower()]
    if full_name_cols and first_name_cols:
        relationships.append({
            "type": "composed_of",
            "source": full_name_cols[0],
            "components": [c for c in df.columns if "name" in c.lower() and "full" not in c.lower()],
            "description": "Full name composed from first + last name",
        })

    # Score → Tier
    score_cols = [c for c in df.columns if "score" in c.lower()]
    tier_cols = [c for c in df.columns if "tier" in c.lower()]
    if score_cols and tier_cols:
        relationships.append({
            "type": "derived_from",
            "source": score_cols[0],
            "target": tier_cols[0],
            "description": "Tier is derived from score thresholds",
        })

    return relationships


def _generate_usage_notes(df: pd.DataFrame) -> list[str]:
    """Generate usage notes and warnings."""
    notes = []

    if df.duplicated().sum() > 0:
        notes.append("Contains duplicate rows — deduplicate before analysis")

    high_null_cols = [c for c in df.columns if df[c].isna().mean() > 0.5]
    if high_null_cols:
        notes.append(f"Columns with >50% null: {', '.join(high_null_cols[:5])}")

    pii_cols = [c for c in df.columns if any(k in c.lower() for k in ["email", "phone", "ssn", "name"])]
    if pii_cols:
        notes.append(f"Contains PII fields: {', '.join(pii_cols[:5])} — handle with care")

    if len(df) < 100:
        notes.append("Small dataset — statistical analysis may not be reliable")

    return notes


def generate_data_dictionary(df: pd.DataFrame) -> str:
    """Generate a markdown data dictionary."""
    lines = ["# Data Dictionary\n"]
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
    lines.append(f"Records: {len(df)} | Columns: {len(df.columns)}\n")
    lines.append("| Column | Type | Semantic | Null% | Unique | Description |")
    lines.append("|--------|------|----------|-------|--------|-------------|")

    for col in df.columns:
        series = df[col]
        sem = _infer_semantic_type(col, series)
        null_pct = f"{series.isna().mean():.0%}"
        unique = series.nunique()
        desc = _generate_column_description(col, series).split(".")[0]
        lines.append(f"| {col} | {series.dtype} | {sem} | {null_pct} | {unique} | {desc} |")

    return "\n".join(lines)
