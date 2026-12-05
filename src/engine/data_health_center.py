"""Data health scan: one report over nine checks in six groups.

Groups and checks:
- completeness: share of filled cells, columns with many blanks
- validity: email format, phone length (filled cells only)
- consistency: values that differ only by letter case
- uniqueness: repeated emails, fully repeated rows
- freshness: age of the newest date in each date column
- formatting: stray spaces at the ends, double spaces

A group that has nothing to check (no email or phone column, no date column)
gets no score: it shows as None, is listed under ``dimensions_not_measured``
and is left out of the overall score. No filler value is used.
"""

from __future__ import annotations

import re
from datetime import datetime

import pandas as pd

from engine import columns as cols

CHECKS = {
    "completeness": ["cell_fill_rate", "column_missing_rate"],
    "validity": ["email_format", "phone_length"],
    "consistency": ["letter_case_variants"],
    "uniqueness": ["duplicate_emails", "duplicate_rows"],
    "freshness": ["newest_date_age"],
    "formatting": ["outer_whitespace", "double_spaces"],
}

WEIGHTS = {"completeness": 0.25, "validity": 0.20, "consistency": 0.20,
           "uniqueness": 0.15, "freshness": 0.10, "formatting": 0.10}

_EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_DATE_WORDS = {"date", "created", "updated", "modified", "timestamp", "datetime"}


def _phone_digits(value) -> str:
    """Digits of a phone cell. A number read as a float ("4155550101.0") loses the ".0"."""
    raw = cols.text(value)
    if re.fullmatch(r"\+?\d+\.0", raw):
        raw = raw[:-2]
    return re.sub(r"\D", "", raw)


def _is_date_column(name, series: pd.Series) -> bool:
    """True for a column that holds dates: a datetime column, or text with a date-like name.

    Names are matched on whole words, so "days_since_update" is not a date.
    Number and yes/no columns are never read as dates.
    """
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return False
    lower = str(name).lower()
    words = set(re.findall(r"[a-z]+", lower))
    return bool(words & _DATE_WORDS) or lower.endswith("_at") or lower.endswith("_on")


class DataHealthCenter:
    """Runs the health scan and keeps the history of results."""

    def __init__(self):
        self.scan_history: list[dict] = []
        self.issue_registry: list[dict] = []
        self.health_scores: dict[str, float | None] = {}

    def full_scan(self, df: pd.DataFrame) -> dict:
        """Run the data health scan: nine checks in six groups (see module docstring).

        ``dimension_scores`` holds 0 to 100 per group, or None when the group
        had nothing to check. The overall score is the weighted mean of the
        groups that were measured.
        """
        df = df.copy()
        issues = []
        scores = {}

        for name, check in (
            ("completeness", self._check_completeness),
            ("validity", self._check_validity),
            ("consistency", self._check_consistency),
            ("uniqueness", self._check_uniqueness),
            ("freshness", self._check_freshness),
            ("formatting", self._check_formatting),
        ):
            result = check(df)
            issues.extend(result["issues"])
            scores[name] = result["score"]

        # Overall health score: weighted mean of the groups that were measured
        measured = {k: v for k, v in scores.items() if v is not None}
        weight_sum = sum(WEIGHTS[k] for k in measured)
        overall = sum(measured[k] * WEIGHTS[k] for k in measured) / weight_sum if weight_sum > 0 else 0.0

        # Severity distribution
        severity_counts = {"critical": 0, "warning": 0, "info": 0}
        for issue in issues:
            severity_counts[issue.get("severity", "info")] += 1

        report = {
            "overall_health_score": round(overall, 1),
            "health_grade": self._score_to_grade(overall),
            "dimension_scores": scores,
            "dimensions_not_measured": [k for k, v in scores.items() if v is None],
            "checks_run": {k: v for k, v in CHECKS.items() if scores.get(k) is not None},
            "total_issues": len(issues),
            "severity_distribution": severity_counts,
            "issues": issues,
            "records_scanned": len(df),
            "columns_scanned": len(df.columns),
            "scanned_at": datetime.now().isoformat(),
            "recommendations": self._generate_recommendations(issues, scores),
        }

        self.scan_history.append(report)
        self.issue_registry = issues
        self.health_scores = scores
        return report

    def get_trend(self) -> list[dict]:
        """Get health score trend over time."""
        return [
            {
                "score": s["overall_health_score"],
                "grade": s["health_grade"],
                "issues": s["total_issues"],
                "scanned_at": s["scanned_at"],
            }
            for s in self.scan_history
        ]

    def get_issues(self, severity: str = None, dimension: str = None) -> list[dict]:
        """Get filtered issues."""
        issues = self.issue_registry
        if severity:
            issues = [i for i in issues if i.get("severity") == severity]
        if dimension:
            issues = [i for i in issues if i.get("dimension") == dimension]
        return issues

    def get_stats(self) -> dict:
        return {
            "total_scans": len(self.scan_history),
            "current_issues": len(self.issue_registry),
            "current_scores": self.health_scores,
            "latest_grade": self.scan_history[-1]["health_grade"] if self.scan_history else "N/A",
        }

    def _check_completeness(self, df: pd.DataFrame) -> dict:
        """Check data completeness."""
        issues = []
        total_cells = df.size
        null_cells = int(df.isnull().sum().sum())
        completeness_pct = (1 - null_cells / total_cells) * 100 if total_cells > 0 else 0

        for col in df.columns:
            if len(df) == 0:
                break
            null_pct = float(df[col].isnull().mean()) * 100
            if null_pct > 20:
                issues.append({
                    "dimension": "completeness",
                    "severity": "critical" if null_pct > 50 else "warning",
                    "column": col,
                    "message": f"{col}: {null_pct:.0f}% missing values",
                    "affected_records": int(df[col].isnull().sum()),
                })

        return {"score": round(completeness_pct, 1), "issues": issues}

    def _check_validity(self, df: pd.DataFrame) -> dict:
        """Check the format of filled email and phone cells.

        Only raw email and phone columns are checked, never engine columns
        such as "email_category". Blank cells are a completeness matter and
        do not count for or against validity.
        """
        issues = []
        valid_count = 0
        total_checks = 0

        for col in cols.email_columns(df):
            filled = df[col][df[col].map(cols.is_filled)]
            valid = filled.map(lambda x: bool(_EMAIL_PATTERN.match(cols.text(x))))
            invalid_count = int((~valid).sum()) if len(valid) else 0
            total_checks += len(filled)
            valid_count += len(filled) - invalid_count
            if invalid_count > 0:
                issues.append({
                    "dimension": "validity",
                    "severity": "critical" if invalid_count > len(df) * 0.1 else "warning",
                    "column": col,
                    "message": f"{col}: {invalid_count} invalid email formats",
                    "affected_records": invalid_count,
                })

        for col in cols.phone_columns(df):
            filled = df[col][df[col].map(cols.is_filled)]
            short_count = int(filled.map(lambda x: len(_phone_digits(x)) < 7).sum()) if len(filled) else 0
            total_checks += len(filled)
            valid_count += len(filled) - short_count
            if short_count > 0:
                issues.append({
                    "dimension": "validity",
                    "severity": "warning",
                    "column": col,
                    "message": f"{col}: {short_count} phone numbers too short",
                    "affected_records": short_count,
                })

        if total_checks == 0:
            return {"score": None, "issues": issues}
        return {"score": round(min(valid_count / total_checks * 100, 100), 1), "issues": issues}

    def _text_columns(self, df: pd.DataFrame) -> list:
        return [c for c in df.columns if cols.is_text_column(df[c])]

    def _check_consistency(self, df: pd.DataFrame) -> dict:
        """Check data consistency across fields."""
        issues = []
        consistency_score = 100.0

        # Check for mixed case in categorical columns
        for col in self._text_columns(df):
            non_null = df[col].dropna()
            if len(non_null) == 0:
                continue
            str_vals = non_null.map(str)
            unique_vals = int(str_vals.nunique())
            if 2 <= unique_vals <= 50:
                lower_unique = int(str_vals.str.lower().nunique())
                if lower_unique < unique_vals:
                    duplicates = unique_vals - lower_unique
                    issues.append({
                        "dimension": "consistency",
                        "severity": "warning",
                        "column": col,
                        "message": f"{col}: {duplicates} case-inconsistent values",
                        "affected_records": duplicates,
                    })
                    consistency_score -= 5

        return {"score": round(max(consistency_score, 0), 1), "issues": issues}

    def _check_uniqueness(self, df: pd.DataFrame) -> dict:
        """Check for duplicates."""
        issues = []
        uniqueness_score = 100.0

        # Check email uniqueness on raw email columns (case and spaces ignored)
        for col in cols.email_columns(df):
            filled = df[col][df[col].map(cols.is_filled)].map(lambda x: cols.text(x).lower())
            dupes = int(filled.duplicated().sum())
            if dupes > 0:
                issues.append({
                    "dimension": "uniqueness",
                    "severity": "critical",
                    "column": col,
                    "message": f"{col}: {dupes} duplicate values",
                    "affected_records": dupes,
                })
                uniqueness_score -= min(dupes / len(df) * 100, 50)

        # Overall row duplicates
        row_dupes = int(df.duplicated().sum())
        if row_dupes > 0:
            issues.append({
                "dimension": "uniqueness",
                "severity": "warning",
                "column": "_all_",
                "message": f"{row_dupes} fully duplicate rows",
                "affected_records": row_dupes,
            })
            uniqueness_score -= 10

        return {"score": round(max(uniqueness_score, 0), 1), "issues": issues}

    def _check_freshness(self, df: pd.DataFrame) -> dict:
        """Check how old the newest value of each date column is.

        Starts at 100 and loses 20 for each date column whose newest value is
        more than a year old. With no readable date column the score is None.
        Dates with a timezone are read correctly.
        """
        issues = []
        freshness_score = 100.0
        measured = False
        now = pd.Timestamp.now(tz="UTC").tz_localize(None)

        for col in df.columns:
            if cols.is_derived(col) or not _is_date_column(col, df[col]):
                continue
            dates = cols.parse_dates(df[col]).dropna()
            if len(dates) == 0:
                continue
            measured = True
            days_old = int((now - dates.max()).days)
            if days_old > 365:
                issues.append({
                    "dimension": "freshness",
                    "severity": "warning",
                    "column": col,
                    "message": f"{col}: most recent record is {days_old} days old",
                    "affected_records": 0,
                })
                freshness_score -= 20

        if not measured:
            return {"score": None, "issues": issues}
        return {"score": round(max(freshness_score, 0), 1), "issues": issues}

    def _check_formatting(self, df: pd.DataFrame) -> dict:
        """Check formatting issues."""
        issues = []
        formatting_score = 100.0

        for col in self._text_columns(df):
            non_null = df[col].dropna()
            if len(non_null) == 0:
                continue
            str_vals = non_null.map(str)

            # Leading/trailing whitespace
            whitespace = int((str_vals != str_vals.str.strip()).sum())
            if whitespace > 0:
                issues.append({
                    "dimension": "formatting",
                    "severity": "info",
                    "column": col,
                    "message": f"{col}: {whitespace} values with extra whitespace",
                    "affected_records": whitespace,
                })
                formatting_score -= 3

            # Double spaces
            double_space = int(str_vals.str.contains("  ", regex=False).sum())
            if double_space > 0:
                issues.append({
                    "dimension": "formatting",
                    "severity": "info",
                    "column": col,
                    "message": f"{col}: {double_space} values with double spaces",
                    "affected_records": double_space,
                })
                formatting_score -= 2

        return {"score": round(max(formatting_score, 0), 1), "issues": issues}

    def _score_to_grade(self, score: float) -> str:
        if score >= 90:
            return "A"
        elif score >= 80:
            return "B"
        elif score >= 70:
            return "C"
        elif score >= 60:
            return "D"
        return "F"

    def _generate_recommendations(self, issues: list, scores: dict) -> list[str]:
        def below(name: str, limit: float) -> bool:
            value = scores.get(name)
            return value is not None and value < limit

        recs = []
        if below("completeness", 80):
            recs.append("Run data enrichment to fill missing fields")
        if below("uniqueness", 90):
            recs.append("Run deduplication to merge duplicate records")
        if below("validity", 90):
            recs.append("Run validation rules and fix invalid formats")
        if below("consistency", 85):
            recs.append("Apply standardization templates for consistent formatting")
        if below("formatting", 90):
            recs.append("Run import cleanser to fix whitespace and formatting")
        if below("freshness", 90):
            recs.append("Refresh stale records: the newest dates are more than a year old")
        if not recs:
            recs.append("No problem found by the checks that ran. Continue monitoring.")
        return recs
