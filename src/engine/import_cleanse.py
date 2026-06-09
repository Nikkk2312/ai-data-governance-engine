"""Import cleansing — clean data before it enters the system."""

from __future__ import annotations

import re
from datetime import datetime

import pandas as pd


class ImportCleanser:
    """Applies cleaning rules during data import (before it enters the pipeline)."""

    def __init__(self):
        self.rules_applied: list[str] = []
        self.issues_fixed: int = 0

    def cleanse(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        """Apply all import cleansing rules. Returns (cleaned_df, report)."""
        df = df.copy()
        self.rules_applied = []
        self.issues_fixed = 0
        report = {"before_records": len(df), "before_columns": len(df.columns)}

        # 1. Remove completely empty rows
        empty_rows = df.isna().all(axis=1).sum()
        if empty_rows > 0:
            df = df.dropna(how="all")
            self._record("remove_empty_rows", int(empty_rows))

        # 2. Remove completely empty columns
        empty_cols = [c for c in df.columns if df[c].isna().all()]
        if empty_cols:
            df = df.drop(columns=empty_cols)
            self._record("remove_empty_columns", len(empty_cols))

        # 3. Strip whitespace from all string columns
        str_cols = df.select_dtypes(include=["object"]).columns
        whitespace_fixed = 0
        for col in str_cols:
            before = df[col].copy()
            df[col] = df[col].apply(lambda x: x.strip() if isinstance(x, str) else x)
            whitespace_fixed += int((before != df[col]).sum())
        if whitespace_fixed > 0:
            self._record("strip_whitespace", whitespace_fixed)

        # 4. Remove double spaces
        double_space_fixed = 0
        for col in str_cols:
            if col in df.columns:
                before = df[col].copy()
                df[col] = df[col].apply(lambda x: re.sub(r"\s+", " ", x) if isinstance(x, str) else x)
                double_space_fixed += int((before != df[col]).sum())
        if double_space_fixed > 0:
            self._record("remove_double_spaces", double_space_fixed)

        # 5. Normalize email fields
        email_cols = [c for c in df.columns if "email" in c.lower()]
        email_fixed = 0
        for col in email_cols:
            before = df[col].copy()
            df[col] = df[col].apply(self._clean_email)
            email_fixed += int((before != df[col]).sum())
        if email_fixed > 0:
            self._record("normalize_emails", email_fixed)

        # 6. Remove special/invisible characters
        invisible_fixed = 0
        for col in str_cols:
            if col in df.columns:
                before = df[col].copy()
                df[col] = df[col].apply(
                    lambda x: re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b\u200c\u200d\ufeff]", "", x)
                    if isinstance(x, str) else x
                )
                invisible_fixed += int((before != df[col]).sum())
        if invisible_fixed > 0:
            self._record("remove_invisible_chars", invisible_fixed)

        # 7. Standardize null representations
        null_variants = ["null", "NULL", "None", "none", "N/A", "n/a", "NA", "na",
                         "#N/A", "#REF!", "#VALUE!", "-", "--", "undefined", "nil"]
        null_fixed = 0
        for col in str_cols:
            if col in df.columns:
                mask = df[col].isin(null_variants)
                null_fixed += int(mask.sum())
                df.loc[mask, col] = None
        if null_fixed > 0:
            self._record("standardize_nulls", null_fixed)

        # 8. Remove duplicate column names (keep first)
        if df.columns.duplicated().any():
            dup_count = int(df.columns.duplicated().sum())
            df = df.loc[:, ~df.columns.duplicated()]
            self._record("remove_duplicate_columns", dup_count)

        # 9. Clean column names (lowercase, replace spaces with underscores)
        original_cols = list(df.columns)
        df.columns = [self._clean_column_name(c) for c in df.columns]
        renamed = sum(1 for a, b in zip(original_cols, df.columns) if a != b)
        if renamed > 0:
            self._record("clean_column_names", renamed)

        # 10. Remove rows that are just headers repeated
        if len(df) > 1:
            header_rows = df[df.apply(
                lambda row: all(str(row[c]).lower() == c.lower() for c in df.columns[:3] if pd.notna(row[c])),
                axis=1
            )]
            if len(header_rows) > 0:
                df = df.drop(header_rows.index)
                self._record("remove_repeated_headers", len(header_rows))

        report.update({
            "after_records": len(df),
            "after_columns": len(df.columns),
            "rules_applied": self.rules_applied,
            "total_issues_fixed": self.issues_fixed,
        })

        return df, report

    def _clean_email(self, val) -> str | None:
        """Clean a single email value."""
        if not isinstance(val, str):
            return val
        email = val.strip().lower()
        # Remove mailto: prefix
        if email.startswith("mailto:"):
            email = email[7:]
        # Remove angle brackets
        email = email.strip("<>")
        return email if "@" in email else val

    def _clean_column_name(self, name: str) -> str:
        """Standardize a column name."""
        clean = str(name).strip().lower()
        clean = re.sub(r"[^\w\s]", "", clean)
        clean = re.sub(r"\s+", "_", clean)
        return clean

    def _record(self, rule: str, count: int):
        self.rules_applied.append({"rule": rule, "fixed": count})
        self.issues_fixed += count
