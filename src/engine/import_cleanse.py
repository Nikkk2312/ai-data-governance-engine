"""Import cleansing: clean data before it enters the system."""

from __future__ import annotations

import re

import pandas as pd

from engine.columns import country_columns, email_columns, is_filled, is_text_column

# Text that means "no value" in exported files.
NULL_VARIANTS = ["null", "NULL", "None", "none", "N/A", "n/a", "NA", "na",
                 "#N/A", "#REF!", "#VALUE!", "-", "--", "undefined", "nil"]

# "NA" is also the ISO code for Namibia, so in a country column it is a value.
_COUNTRY_SAFE_NULLS = [v for v in NULL_VARIANTS if v.lower() != "na"]

_INVISIBLE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b\u200c\u200d\ufeff]")


def _changed(before: pd.Series, after: pd.Series) -> int:
    """How many cells differ. A cell that was empty and is still empty has not changed."""
    both_empty = before.isna() & after.isna()
    same = (before == after).fillna(False).astype(bool)
    return int((~(same | both_empty)).sum())


def _holds_country(col) -> bool:
    lower = str(col).lower()
    return "country" in lower or lower in ("nation", "iso", "iso2", "iso_code", "cc")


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
        empty_cols = [i for i in range(df.shape[1]) if df.iloc[:, i].isna().all()]
        if empty_cols:
            keep = [i for i in range(df.shape[1]) if i not in set(empty_cols)]
            df = df.iloc[:, keep]
            self._record("remove_empty_columns", len(empty_cols))

        # 3. Duplicate column names. Names that differ only by case or spacing
        # ("Email", "EMAIL") end up the same after cleaning. A copy with the
        # same values is dropped. A copy with different values is kept under a
        # numbered name, so no data is lost.
        original_cols = list(df.columns)
        cleaned = [self._clean_column_name(c) for c in original_cols]
        final_names: list[str | None] = []
        first_position: dict[str, int] = {}
        taken: set[str] = set()
        dropped = 0
        for position, name in enumerate(cleaned):
            if name not in first_position:
                first_position[name] = position
                taken.add(name)
                final_names.append(name)
                continue
            if df.iloc[:, position].equals(df.iloc[:, first_position[name]]):
                final_names.append(None)
                dropped += 1
                continue
            suffix = 2
            while f"{name}_{suffix}" in taken or f"{name}_{suffix}" in cleaned:
                suffix += 1
            taken.add(f"{name}_{suffix}")
            final_names.append(f"{name}_{suffix}")
        if dropped:
            keep = [i for i, name in enumerate(final_names) if name is not None]
            df = df.iloc[:, keep]
            original_cols = [original_cols[i] for i in keep]
            final_names = [name for name in final_names if name is not None]
            self._record("remove_duplicate_columns", dropped)

        # 4. Clean column names (lowercase, replace spaces with underscores)
        df.columns = final_names
        renamed = sum(1 for a, b in zip(original_cols, final_names) if a != b)

        str_cols = [c for c in df.columns if is_text_column(df[c])]

        # 5. Strip whitespace from all text columns
        whitespace_fixed = 0
        for col in str_cols:
            before = df[col].copy()
            df[col] = df[col].apply(lambda x: x.strip() if isinstance(x, str) else x)
            whitespace_fixed += _changed(before, df[col])
        if whitespace_fixed > 0:
            self._record("strip_whitespace", whitespace_fixed)

        # 6. Remove double spaces
        double_space_fixed = 0
        for col in str_cols:
            before = df[col].copy()
            df[col] = df[col].apply(lambda x: re.sub(r"\s+", " ", x) if isinstance(x, str) else x)
            double_space_fixed += _changed(before, df[col])
        if double_space_fixed > 0:
            self._record("remove_double_spaces", double_space_fixed)

        # 7. Normalize email fields (columns that hold addresses, not "email_category")
        email_fixed = 0
        for col in email_columns(df):
            before = df[col].copy()
            df[col] = df[col].apply(self._clean_email)
            email_fixed += _changed(before, df[col])
        if email_fixed > 0:
            self._record("normalize_emails", email_fixed)

        # 8. Remove special/invisible characters
        invisible_fixed = 0
        for col in str_cols:
            before = df[col].copy()
            df[col] = df[col].apply(lambda x: _INVISIBLE.sub("", x) if isinstance(x, str) else x)
            invisible_fixed += _changed(before, df[col])
        if invisible_fixed > 0:
            self._record("remove_invisible_chars", invisible_fixed)

        # 9. Standardize null representations
        country_cols = set(country_columns(df)) | {c for c in df.columns if _holds_country(c)}
        null_fixed = 0
        for col in str_cols:
            variants = _COUNTRY_SAFE_NULLS if col in country_cols else NULL_VARIANTS
            mask = df[col].isin(variants)
            null_fixed += int(mask.sum())
            if mask.any():
                df.loc[mask, col] = None
        if null_fixed > 0:
            self._record("standardize_nulls", null_fixed)

        if renamed > 0:
            self._record("clean_column_names", renamed)

        # 10. Remove rows that are just the header repeated. Such a row has the
        # column name in each of its leading cells. A row whose leading cells
        # are empty is data, not a header.
        if len(df) > 1 and len(df.columns) > 0:
            lead_cols = list(df.columns[:3])

            def is_header(row) -> bool:
                return all(
                    is_filled(row[c]) and self._clean_column_name(row[c]) == c
                    for c in lead_cols
                )

            header_mask = df[lead_cols].apply(is_header, axis=1).astype(bool).to_numpy()
            if header_mask.any():
                df = df[~header_mask]
                self._record("remove_repeated_headers", int(header_mask.sum()))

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
