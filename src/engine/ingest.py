"""Data ingestion and initial profiling."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def load_file(path: str | Path, sample_size: int | None = None) -> pd.DataFrame:
    """Load a data file into a DataFrame. Supports CSV, JSON, XLSX."""
    path = Path(path)
    suffix = path.suffix.lower()

    loaders = {
        ".csv": lambda: pd.read_csv(path),
        ".json": lambda: pd.DataFrame(json.loads(path.read_text(encoding="utf-8"))),
        ".xlsx": lambda: pd.read_excel(path),
    }

    if suffix not in loaders:
        raise ValueError(f"Unsupported format: {suffix}. Use one of: {list(loaders.keys())}")

    df = loaders[suffix]()

    if sample_size and sample_size < len(df):
        df = df.head(sample_size)

    return df


def profile_dataset(df: pd.DataFrame) -> dict:
    """Generate column-level profiling stats — the 'before' snapshot."""
    total_rows = len(df)
    profile = {
        "total_records": total_rows,
        "total_fields": len(df.columns),
        "columns": {},
    }

    for col in df.columns:
        series = df[col]
        non_null = series.notna().sum()
        fill_rate = non_null / total_rows if total_rows > 0 else 0
        distinct = series.nunique()

        col_profile = {
            "fill_rate": round(fill_rate, 4),
            "non_null_count": int(non_null),
            "null_count": int(total_rows - non_null),
            "distinct_values": int(distinct),
            "dtype": str(series.dtype),
        }

        # Detect format anomalies for string columns
        if series.dtype == "object":
            sample_values = series.dropna().head(5).tolist()
            col_profile["sample_values"] = sample_values

            # Flag mixed casing
            if series.dropna().apply(str).str.isupper().any():
                col_profile["anomalies"] = col_profile.get("anomalies", [])
                col_profile["anomalies"].append("contains_all_caps")

        profile["columns"][col] = col_profile

    return profile
