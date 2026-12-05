"""Quality rules from data patterns: suggest validation rules and flag unusual values.

Everything here is plain statistics on the data that is passed in: null
rates, mean and standard deviation, distinct counts and text lengths. No
model is trained or called. The "confidence" on a rule is a fixed number
for its rule type, not a measured probability.
"""

from __future__ import annotations

import pandas as pd

from engine import columns as cols

RULES_NOTE = (
    "Rules are suggested from simple statistics on this data. "
    "Each confidence is a fixed number for the rule type, not a measured probability."
)

ANOMALY_NOTE = (
    "Values are flagged with simple statistics (distance from the mean, text length, "
    "rare values, null rate). Nothing is learned from other data."
)


def _is_number_column(series: pd.Series) -> bool:
    """True for number columns. True/False flags are not numbers to put a range on."""
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


class AIQualityRuleGenerator:
    """Suggests data quality rules from observed patterns, using statistics only."""

    def __init__(self):
        self.generated_rules: list[dict] = []
        self.anomalies_detected: list[dict] = []

    def generate_rules(self, df: pd.DataFrame) -> dict:
        """Analyze data and suggest quality rules from its statistics."""
        rules = []
        email_cols = set(cols.email_columns(df))

        for position, col in enumerate(df.columns):
            col_rules = self._analyze_column(df.iloc[:, position], col, is_email=col in email_cols)
            rules.extend(col_rules)

        # Cross-column rules
        cross_rules = self._analyze_cross_column(df)
        rules.extend(cross_rules)

        self.generated_rules = rules
        return {
            "rules_generated": len(rules),
            "rules": rules,
            "columns_analyzed": len(df.columns),
            "method": "statistics",
            "note": RULES_NOTE,
        }

    def detect_anomalies(self, df: pd.DataFrame) -> dict:
        """Flag unusual values in every column with simple statistics (no model)."""
        anomalies = []

        for position, col in enumerate(df.columns):
            col_anomalies = self._detect_column_anomalies(df.iloc[:, position], col)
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
            "method": "statistics",
            "note": ANOMALY_NOTE,
        }

    def get_rules(self) -> list[dict]:
        return self.generated_rules

    def get_anomalies(self) -> list[dict]:
        return self.anomalies_detected

    def _analyze_column(self, series: pd.Series, col_name: str, is_email: bool = None) -> list[dict]:
        """Generate rules for a single column.

        ``is_email`` says whether the column holds email addresses. Left
        out, the column name and values decide ("email_category" and other
        columns about an email are not email columns).
        """
        rules = []
        non_null = series.dropna()

        if len(non_null) == 0:
            return rules

        if is_email is None:
            is_email = bool(cols.email_columns(pd.DataFrame({col_name: series})))

        # Null rate rule
        null_rate = float(series.isna().sum()) / len(series)
        if null_rate < 0.05:
            rules.append({
                "column": col_name,
                "rule_type": "not_null",
                "description": f"{col_name} should not be null (current: {null_rate:.1%} null)",
                "threshold": 0.05,
                "confidence": 0.9,
            })

        # Numeric columns
        if _is_number_column(non_null):
            mean = float(non_null.mean())
            std = float(non_null.std()) if len(non_null) > 1 else 0.0
            if std > 0:
                rules.append({
                    "column": col_name,
                    "rule_type": "range",
                    "description": f"{col_name} should be between {mean - 3*std:.2f} and {mean + 3*std:.2f}",
                    "min_value": round(mean - 3 * std, 2),
                    "max_value": round(mean + 3 * std, 2),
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
            if is_email or str_vals.str.contains("@", regex=False).mean() > 0.8:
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
        numeric_cols = [position for position in range(df.shape[1])
                        if _is_number_column(df.iloc[:, position])][:5]
        for place, first in enumerate(numeric_cols):
            for second in numeric_cols[place + 1:]:
                col1, col2 = df.columns[first], df.columns[second]
                corr = df.iloc[:, first].corr(df.iloc[:, second])
                if pd.notna(corr) and abs(corr) > 0.8:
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

        # High null rate. Checked first, so a column that is almost empty is still reported.
        null_rate = float(series.isna().sum()) / len(series) if len(series) else 0.0
        if null_rate > 0.5:
            anomalies.append({
                "column": col_name,
                "type": "high_null_rate",
                "severity": "high",
                "null_pct": round(null_rate * 100, 1),
                "description": f"{col_name} has {null_rate:.0%} null values",
            })

        # Too few values to say what is usual
        if len(non_null) < 5:
            return anomalies

        # Numeric anomalies
        if _is_number_column(non_null):
            mean = float(non_null.mean())
            std = float(non_null.std())
            if std > 0:
                z_scores = ((non_null - mean) / std).abs()
                outliers = int((z_scores > 3).sum())
                if outliers > 0:
                    anomalies.append({
                        "column": col_name,
                        "type": "statistical_outliers",
                        "severity": "medium",
                        "count": outliers,
                        "description": f"{outliers} values are >3 std from mean in {col_name}",
                    })

            # Sudden zeros
            zero_ratio = float((non_null == 0).mean())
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
                long_outliers = int((lengths > lengths.mean() + 3 * lengths.std()).sum())
                if long_outliers > 0:
                    anomalies.append({
                        "column": col_name,
                        "type": "unusual_length",
                        "severity": "low",
                        "count": long_outliers,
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

        return anomalies
