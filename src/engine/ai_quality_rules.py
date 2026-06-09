"""AI-powered quality rules — auto-generate validation rules from data patterns."""

from __future__ import annotations

import re
from collections import defaultdict

import pandas as pd
import numpy as np


class AIQualityRuleGenerator:
    """Generates data quality rules automatically from observed patterns."""

    def __init__(self):
        self.generated_rules: list[dict] = []
        self.anomalies_detected: list[dict] = []

    def generate_rules(self, df: pd.DataFrame) -> dict:
        """Analyze data and auto-generate quality rules."""
        rules = []

        for col in df.columns:
            col_rules = self._analyze_column(df[col], col)
            rules.extend(col_rules)

        # Cross-column rules
        cross_rules = self._analyze_cross_column(df)
        rules.extend(cross_rules)

        self.generated_rules = rules
        return {
            "rules_generated": len(rules),
            "rules": rules,
            "columns_analyzed": len(df.columns),
        }

    def detect_anomalies(self, df: pd.DataFrame) -> dict:
        """AI-powered anomaly detection across all columns."""
        anomalies = []

        for col in df.columns:
            col_anomalies = self._detect_column_anomalies(df[col], col)
            anomalies.extend(col_anomalies)

        self.anomalies_detected = anomalies

        return {
            "total_anomalies": len(anomalies),
            "anomalies": anomalies,
            "severity_distribution": {
                "high": sum(1 for a in anomalies if a["severity"] == "high"),
                "medium": sum(1 for a in anomalies if a["severity"] == "medium"),
                "low": sum(1 for a in anomalies if a["severity"] == "low"),
            },
        }

    def get_rules(self) -> list[dict]:
        return self.generated_rules

    def get_anomalies(self) -> list[dict]:
        return self.anomalies_detected

    def _analyze_column(self, series: pd.Series, col_name: str) -> list[dict]:
        """Generate rules for a single column."""
        rules = []
        non_null = series.dropna()

        if len(non_null) == 0:
            return rules

        # Null rate rule
        null_rate = series.isnull().mean()
        if null_rate < 0.05:
            rules.append({
                "column": col_name,
                "rule_type": "not_null",
                "description": f"{col_name} should not be null (current: {null_rate:.1%} null)",
                "threshold": 0.05,
                "confidence": 0.9,
            })

        # Numeric columns
        if pd.api.types.is_numeric_dtype(non_null):
            mean = non_null.mean()
            std = non_null.std()
            if std > 0:
                rules.append({
                    "column": col_name,
                    "rule_type": "range",
                    "description": f"{col_name} should be between {mean - 3*std:.2f} and {mean + 3*std:.2f}",
                    "min_value": round(float(mean - 3 * std), 2),
                    "max_value": round(float(mean + 3 * std), 2),
                    "confidence": 0.85,
                })

            # Non-negative rule
            if non_null.min() >= 0:
                rules.append({
                    "column": col_name,
                    "rule_type": "non_negative",
                    "description": f"{col_name} should be >= 0",
                    "confidence": 0.95,
                })

        # String columns
        else:
            str_vals = non_null.astype(str)

            # Email pattern
            if col_name.lower().count("email") or str_vals.str.contains("@").mean() > 0.8:
                rules.append({
                    "column": col_name,
                    "rule_type": "email_format",
                    "description": f"{col_name} should be a valid email format",
                    "confidence": 0.95,
                })

            # Uniqueness rule
            unique_ratio = str_vals.nunique() / len(str_vals)
            if unique_ratio > 0.95:
                rules.append({
                    "column": col_name,
                    "rule_type": "unique",
                    "description": f"{col_name} should have unique values ({unique_ratio:.1%} unique)",
                    "confidence": 0.8,
                })

            # Max length rule
            max_len = str_vals.str.len().max()
            if max_len and max_len < 200:
                rules.append({
                    "column": col_name,
                    "rule_type": "max_length",
                    "description": f"{col_name} should be <= {int(max_len)} characters",
                    "max_length": int(max_len),
                    "confidence": 0.7,
                })

            # Allowed values (if low cardinality)
            if 2 <= str_vals.nunique() <= 20:
                allowed = str_vals.unique().tolist()
                rules.append({
                    "column": col_name,
                    "rule_type": "allowed_values",
                    "description": f"{col_name} should be one of {len(allowed)} known values",
                    "allowed_values": allowed[:20],
                    "confidence": 0.75,
                })

        return rules

    def _analyze_cross_column(self, df: pd.DataFrame) -> list[dict]:
        """Generate cross-column rules."""
        rules = []

        # Check for columns that should correlate
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) >= 2:
            for i, col1 in enumerate(numeric_cols[:5]):
                for col2 in numeric_cols[i+1:5]:
                    corr = df[col1].corr(df[col2])
                    if abs(corr) > 0.8:
                        rules.append({
                            "columns": [col1, col2],
                            "rule_type": "correlation",
                            "description": f"{col1} and {col2} are highly correlated ({corr:.2f})",
                            "correlation": round(float(corr), 3),
                            "confidence": 0.7,
                        })

        return rules

    def _detect_column_anomalies(self, series: pd.Series, col_name: str) -> list[dict]:
        """Detect anomalies in a column."""
        anomalies = []
        non_null = series.dropna()

        if len(non_null) < 5:
            return anomalies

        # Numeric anomalies
        if pd.api.types.is_numeric_dtype(non_null):
            mean = non_null.mean()
            std = non_null.std()
            if std > 0:
                z_scores = abs((non_null - mean) / std)
                outliers = (z_scores > 3).sum()
                if outliers > 0:
                    anomalies.append({
                        "column": col_name,
                        "type": "statistical_outliers",
                        "severity": "medium",
                        "count": int(outliers),
                        "description": f"{outliers} values are >3 std from mean in {col_name}",
                    })

            # Sudden zeros
            zero_ratio = (non_null == 0).mean()
            if 0 < zero_ratio < 0.1:
                anomalies.append({
                    "column": col_name,
                    "type": "unexpected_zeros",
                    "severity": "low",
                    "count": int((non_null == 0).sum()),
                    "description": f"Unexpected zero values in {col_name} ({zero_ratio:.1%})",
                })

        # String anomalies
        else:
            str_vals = non_null.astype(str)

            # Unusual lengths
            lengths = str_vals.str.len()
            if lengths.std() > 0:
                long_outliers = (lengths > lengths.mean() + 3 * lengths.std()).sum()
                if long_outliers > 0:
                    anomalies.append({
                        "column": col_name,
                        "type": "unusual_length",
                        "severity": "low",
                        "count": int(long_outliers),
                        "description": f"{long_outliers} unusually long values in {col_name}",
                    })

            # New/rare values (if low cardinality expected)
            if str_vals.nunique() <= 50:
                value_counts = str_vals.value_counts()
                rare = value_counts[value_counts == 1]
                if len(rare) > 0 and len(rare) / len(value_counts) > 0.5:
                    anomalies.append({
                        "column": col_name,
                        "type": "many_rare_values",
                        "severity": "medium",
                        "count": len(rare),
                        "description": f"{len(rare)} values appear only once in {col_name}",
                    })

        # High null rate spike
        null_rate = series.isnull().mean()
        if null_rate > 0.5:
            anomalies.append({
                "column": col_name,
                "type": "high_null_rate",
                "severity": "high",
                "null_pct": round(null_rate * 100, 1),
                "description": f"{col_name} has {null_rate:.0%} null values",
            })

        return anomalies
