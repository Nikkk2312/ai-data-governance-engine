"""Data profiling — statistical distributions, column analysis, and anomaly detection."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd


def profile_column(series: pd.Series) -> dict:
    """Generate statistical profile for a single column."""
    profile = {
        "name": series.name,
        "dtype": str(series.dtype),
        "total_count": len(series),
        "null_count": int(series.isna().sum()),
        "null_rate": round(series.isna().mean(), 4),
        "unique_count": int(series.nunique()),
        "unique_rate": round(series.nunique() / len(series), 4) if len(series) > 0 else 0,
    }

    non_null = series.dropna()

    if len(non_null) == 0:
        profile["empty"] = True
        return profile

    # Boolean (check before numeric since bool is technically numeric)
    if pd.api.types.is_bool_dtype(series):
        profile["type"] = "boolean"
        profile["true_count"] = int(non_null.sum())
        profile["false_count"] = int(len(non_null) - non_null.sum())
        profile["true_rate"] = round(float(non_null.mean()), 4)
        return profile

    # Numeric columns
    if pd.api.types.is_numeric_dtype(series):
        profile["type"] = "numeric"
        profile["mean"] = round(float(non_null.mean()), 4)
        profile["median"] = round(float(non_null.median()), 4)
        profile["std"] = round(float(non_null.std()), 4) if len(non_null) > 1 else 0
        profile["min"] = float(non_null.min())
        profile["max"] = float(non_null.max())
        profile["q25"] = round(float(non_null.quantile(0.25)), 4)
        profile["q75"] = round(float(non_null.quantile(0.75)), 4)
        profile["iqr"] = round(profile["q75"] - profile["q25"], 4)
        try:
            profile["skewness"] = round(float(non_null.skew()), 4) if len(non_null) > 2 else 0
            profile["kurtosis"] = round(float(non_null.kurtosis()), 4) if len(non_null) > 3 else 0
        except (TypeError, ValueError):
            profile["skewness"] = 0
            profile["kurtosis"] = 0
        profile["zeros"] = int((non_null == 0).sum())
        profile["negatives"] = int((non_null < 0).sum())

        # Outlier detection (IQR method)
        lower = profile["q25"] - 1.5 * profile["iqr"]
        upper = profile["q75"] + 1.5 * profile["iqr"]
        outliers = non_null[(non_null < lower) | (non_null > upper)]
        profile["outlier_count"] = int(len(outliers))
        profile["outlier_rate"] = round(len(outliers) / len(non_null), 4)

    # String columns
    elif pd.api.types.is_string_dtype(series) or pd.api.types.is_object_dtype(series):
        profile["type"] = "string"
        str_series = non_null.astype(str)
        lengths = str_series.str.len()
        profile["avg_length"] = round(float(lengths.mean()), 2)
        profile["min_length"] = int(lengths.min())
        profile["max_length"] = int(lengths.max())
        profile["empty_strings"] = int((str_series == "").sum())

        # Top values
        top = non_null.value_counts().head(5)
        profile["top_values"] = [
            {"value": str(v), "count": int(c)} for v, c in top.items()
        ]

        # Pattern detection
        profile["has_numbers"] = int(str_series.str.contains(r"\d", na=False).sum())
        profile["has_special_chars"] = int(str_series.str.contains(r"[^a-zA-Z0-9\s]", na=False).sum())
        profile["all_uppercase"] = int(str_series.str.isupper().sum())
        profile["all_lowercase"] = int(str_series.str.islower().sum())

    # DateTime columns
    elif pd.api.types.is_datetime64_any_dtype(series):
        profile["type"] = "datetime"
        profile["min_date"] = str(non_null.min())
        profile["max_date"] = str(non_null.max())
        profile["range_days"] = (non_null.max() - non_null.min()).days

    # Boolean (already handled above, but keep as fallback)
    elif pd.api.types.is_bool_dtype(series):
        profile["type"] = "boolean"
        profile["true_count"] = int(non_null.sum())
        profile["false_count"] = int(len(non_null) - non_null.sum())
        profile["true_rate"] = round(float(non_null.mean()), 4)

    return profile


def profile_dataframe(df: pd.DataFrame) -> dict:
    """Generate comprehensive statistical profile for an entire DataFrame."""
    profiles = {}
    for col in df.columns:
        profiles[col] = profile_column(df[col])

    # Dataset-level stats
    summary = {
        "row_count": len(df),
        "column_count": len(df.columns),
        "total_cells": len(df) * len(df.columns),
        "total_missing": int(df.isna().sum().sum()),
        "completeness": round(1 - df.isna().sum().sum() / (len(df) * len(df.columns)), 4) if len(df) > 0 else 0,
        "duplicate_rows": int(df.duplicated().sum()),
        "memory_bytes": int(df.memory_usage(deep=True).sum()),
        "profiled_at": datetime.now().isoformat(),
    }

    # Column type distribution
    type_counts = {}
    for p in profiles.values():
        t = p.get("type", "unknown")
        type_counts[t] = type_counts.get(t, 0) + 1
    summary["column_types"] = type_counts

    return {"summary": summary, "columns": profiles}


def detect_anomalies(df: pd.DataFrame, baseline_df: pd.DataFrame = None) -> list[dict]:
    """Detect statistical anomalies in data.

    If baseline_df is provided, compare current data against baseline.
    Otherwise, detect anomalies within the current dataset.
    """
    anomalies = []

    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue

        series = df[col].dropna()
        if len(series) < 5:
            continue

        # Self-anomalies: outliers using Z-score
        mean = series.mean()
        std = series.std()
        if std > 0:
            z_scores = ((series - mean) / std).abs()
            extreme = z_scores[z_scores > 3]
            if len(extreme) > 0:
                anomalies.append({
                    "type": "extreme_values",
                    "column": col,
                    "severity": "high" if len(extreme) > len(series) * 0.05 else "medium",
                    "count": int(len(extreme)),
                    "message": f"{col}: {len(extreme)} values exceed 3 standard deviations",
                    "details": {"mean": round(float(mean), 2), "std": round(float(std), 2)},
                })

        # Sudden null spike
        null_rate = df[col].isna().mean()
        if null_rate > 0.5:
            anomalies.append({
                "type": "null_spike",
                "column": col,
                "severity": "high",
                "value": round(null_rate, 3),
                "message": f"{col}: {null_rate:.0%} null values detected",
            })

        # Compare against baseline if provided
        if baseline_df is not None and col in baseline_df.columns:
            baseline_series = baseline_df[col].dropna()
            if len(baseline_series) >= 5 and pd.api.types.is_numeric_dtype(baseline_series):
                b_mean = baseline_series.mean()
                b_std = baseline_series.std()
                if b_std > 0:
                    drift = abs(mean - b_mean) / b_std
                    if drift > 2:
                        anomalies.append({
                            "type": "distribution_drift",
                            "column": col,
                            "severity": "high" if drift > 3 else "medium",
                            "message": f"{col}: mean shifted by {drift:.1f} std from baseline ({b_mean:.2f} -> {mean:.2f})",
                            "details": {
                                "baseline_mean": round(float(b_mean), 2),
                                "current_mean": round(float(mean), 2),
                                "drift_stds": round(float(drift), 2),
                            },
                        })

    # Row count anomaly
    if baseline_df is not None:
        ratio = len(df) / len(baseline_df) if len(baseline_df) > 0 else 0
        if ratio < 0.5 or ratio > 2.0:
            anomalies.append({
                "type": "volume_anomaly",
                "severity": "high",
                "message": f"Row count changed significantly: {len(baseline_df)} -> {len(df)} ({ratio:.1f}x)",
                "details": {"baseline_rows": len(baseline_df), "current_rows": len(df), "ratio": round(ratio, 2)},
            })

    return anomalies


def compute_correlations(df: pd.DataFrame) -> dict:
    """Compute correlations between numeric columns."""
    numeric_df = df.select_dtypes(include=["number"])
    if numeric_df.shape[1] < 2:
        return {"correlations": [], "message": "Need at least 2 numeric columns"}

    corr_matrix = numeric_df.corr()
    correlations = []

    for i in range(len(corr_matrix.columns)):
        for j in range(i + 1, len(corr_matrix.columns)):
            col1 = corr_matrix.columns[i]
            col2 = corr_matrix.columns[j]
            value = corr_matrix.iloc[i, j]
            if not pd.isna(value) and abs(value) > 0.3:
                correlations.append({
                    "column_1": col1,
                    "column_2": col2,
                    "correlation": round(float(value), 4),
                    "strength": "strong" if abs(value) > 0.7 else "moderate",
                })

    correlations.sort(key=lambda x: abs(x["correlation"]), reverse=True)
    return {"correlations": correlations[:20]}


def detect_data_patterns(df: pd.DataFrame) -> list[dict]:
    """Detect common data quality patterns and issues."""
    patterns = []

    for col in df.columns:
        series = df[col].dropna()
        if len(series) == 0:
            continue

        # Constant column (single value)
        if series.nunique() == 1:
            patterns.append({
                "pattern": "constant_column",
                "column": col,
                "message": f"{col}: contains only one value '{series.iloc[0]}'",
                "recommendation": "Consider removing — adds no information",
            })

        # High cardinality (every value unique)
        elif series.nunique() == len(series) and len(series) > 10:
            if pd.api.types.is_object_dtype(series):
                patterns.append({
                    "pattern": "high_cardinality",
                    "column": col,
                    "message": f"{col}: every value is unique ({len(series)} unique values)",
                    "recommendation": "Likely an ID column or needs normalization",
                })

        # Dominant value (one value > 90%)
        if len(series) > 10:
            top_freq = series.value_counts().iloc[0] / len(series)
            if top_freq > 0.9:
                top_val = series.value_counts().index[0]
                patterns.append({
                    "pattern": "dominant_value",
                    "column": col,
                    "message": f"{col}: '{top_val}' appears in {top_freq:.0%} of records",
                    "recommendation": "Low variance — consider if this field adds value",
                })

        # Potential PII patterns in string columns
        if pd.api.types.is_object_dtype(series):
            sample = series.head(100).astype(str)
            # Phone-like patterns
            phone_like = sample.str.match(r"^\+?\d[\d\s\-\(\)]{7,}$").sum()
            if phone_like > len(sample) * 0.5:
                patterns.append({
                    "pattern": "phone_number_column",
                    "column": col,
                    "message": f"{col}: appears to contain phone numbers",
                    "recommendation": "Consider E.164 normalization and PII masking",
                })

    return patterns
