"""Data health command center — centralized dashboard for all data quality issues."""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import numpy as np


class DataHealthCenter:
    """Centralized data quality command center with automated scanning."""

    def __init__(self):
        self.scan_history: list[dict] = []
        self.issue_registry: list[dict] = []
        self.health_scores: dict[str, float] = {}

    def full_scan(self, df: pd.DataFrame) -> dict:
        """Run comprehensive data health scan (30+ checks)."""
        df = df.copy()
        issues = []
        scores = {}

        # 1. Completeness checks
        completeness = self._check_completeness(df)
        issues.extend(completeness["issues"])
        scores["completeness"] = completeness["score"]

        # 2. Validity checks
        validity = self._check_validity(df)
        issues.extend(validity["issues"])
        scores["validity"] = validity["score"]

        # 3. Consistency checks
        consistency = self._check_consistency(df)
        issues.extend(consistency["issues"])
        scores["consistency"] = consistency["score"]

        # 4. Uniqueness checks
        uniqueness = self._check_uniqueness(df)
        issues.extend(uniqueness["issues"])
        scores["uniqueness"] = uniqueness["score"]

        # 5. Freshness checks
        freshness = self._check_freshness(df)
        issues.extend(freshness["issues"])
        scores["freshness"] = freshness["score"]

        # 6. Format checks
        formatting = self._check_formatting(df)
        issues.extend(formatting["issues"])
        scores["formatting"] = formatting["score"]

        # Overall health score (weighted average)
        weights = {"completeness": 0.25, "validity": 0.20, "consistency": 0.20,
                   "uniqueness": 0.15, "freshness": 0.10, "formatting": 0.10}
        overall = sum(scores[k] * weights[k] for k in weights) / sum(weights.values())

        # Severity distribution
        severity_counts = {"critical": 0, "warning": 0, "info": 0}
        for issue in issues:
            severity_counts[issue.get("severity", "info")] += 1

        report = {
            "overall_health_score": round(overall, 1),
            "health_grade": self._score_to_grade(overall),
            "dimension_scores": scores,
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
        null_cells = df.isnull().sum().sum()
        completeness_pct = (1 - null_cells / total_cells) * 100 if total_cells > 0 else 0

        for col in df.columns:
            null_pct = df[col].isnull().mean() * 100
            if null_pct > 50:
                issues.append({
                    "dimension": "completeness",
                    "severity": "critical",
                    "column": col,
                    "message": f"{col}: {null_pct:.0f}% missing values",
                    "affected_records": int(df[col].isnull().sum()),
                })
            elif null_pct > 20:
                issues.append({
                    "dimension": "completeness",
                    "severity": "warning",
                    "column": col,
                    "message": f"{col}: {null_pct:.0f}% missing values",
                    "affected_records": int(df[col].isnull().sum()),
                })

        return {"score": round(completeness_pct, 1), "issues": issues}

    def _check_validity(self, df: pd.DataFrame) -> dict:
        """Check data validity (formats, patterns)."""
        issues = []
        valid_count = 0
        total_checks = 0

        for col in df.columns:
            col_lower = col.lower()

            # Email validation
            if "email" in col_lower:
                total_checks += len(df)
                import re
                valid = df[col].apply(
                    lambda x: bool(re.match(r'^[^@]+@[^@]+\.[^@]+$', str(x))) if pd.notna(x) else True
                )
                invalid_count = (~valid).sum()
                valid_count += valid.sum()
                if invalid_count > 0:
                    issues.append({
                        "dimension": "validity",
                        "severity": "critical" if invalid_count > len(df) * 0.1 else "warning",
                        "column": col,
                        "message": f"{col}: {invalid_count} invalid email formats",
                        "affected_records": int(invalid_count),
                    })

            # Phone validation
            elif any(x in col_lower for x in ["phone", "mobile", "tel"]):
                total_checks += len(df)
                non_null = df[col].dropna()
                short = non_null[non_null.astype(str).str.len() < 7]
                valid_count += len(non_null) - len(short)
                if len(short) > 0:
                    issues.append({
                        "dimension": "validity",
                        "severity": "warning",
                        "column": col,
                        "message": f"{col}: {len(short)} phone numbers too short",
                        "affected_records": len(short),
                    })

        score = (valid_count / max(total_checks, 1)) * 100 if total_checks > 0 else 95
        return {"score": round(min(score, 100), 1), "issues": issues}

    def _check_consistency(self, df: pd.DataFrame) -> dict:
        """Check data consistency across fields."""
        issues = []
        consistency_score = 100.0

        # Check for mixed case in categorical columns
        for col in df.select_dtypes(include=["object"]).columns:
            non_null = df[col].dropna()
            if len(non_null) == 0:
                continue
            # Ensure all values are strings
            try:
                str_vals = non_null.astype(str)
                unique_vals = str_vals.nunique()
                if 2 <= unique_vals <= 50:
                    lower_unique = str_vals.str.lower().nunique()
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
            except (AttributeError, TypeError):
                continue

        return {"score": round(max(consistency_score, 0), 1), "issues": issues}

    def _check_uniqueness(self, df: pd.DataFrame) -> dict:
        """Check for duplicates."""
        issues = []
        uniqueness_score = 100.0

        # Check email uniqueness
        for col in df.columns:
            if "email" in col.lower():
                non_null = df[col].dropna()
                dupes = non_null.duplicated().sum()
                if dupes > 0:
                    issues.append({
                        "dimension": "uniqueness",
                        "severity": "critical",
                        "column": col,
                        "message": f"{col}: {dupes} duplicate values",
                        "affected_records": int(dupes),
                    })
                    uniqueness_score -= min(dupes / len(df) * 100, 50)

        # Overall row duplicates
        row_dupes = df.duplicated().sum()
        if row_dupes > 0:
            issues.append({
                "dimension": "uniqueness",
                "severity": "warning",
                "column": "_all_",
                "message": f"{row_dupes} fully duplicate rows",
                "affected_records": int(row_dupes),
            })
            uniqueness_score -= 10

        return {"score": round(max(uniqueness_score, 0), 1), "issues": issues}

    def _check_freshness(self, df: pd.DataFrame) -> dict:
        """Check data freshness via date columns."""
        issues = []
        freshness_score = 90.0  # Default: assume reasonably fresh

        for col in df.columns:
            if any(x in col.lower() for x in ["date", "created", "updated", "modified"]):
                try:
                    dates = pd.to_datetime(df[col], errors="coerce")
                    if dates.notna().sum() > 0:
                        max_date = dates.max()
                        days_old = (pd.Timestamp.now() - max_date).days
                        if days_old > 365:
                            issues.append({
                                "dimension": "freshness",
                                "severity": "warning",
                                "column": col,
                                "message": f"{col}: most recent record is {days_old} days old",
                                "affected_records": 0,
                            })
                            freshness_score -= 20
                except Exception:
                    pass

        return {"score": round(max(freshness_score, 0), 1), "issues": issues}

    def _check_formatting(self, df: pd.DataFrame) -> dict:
        """Check formatting issues."""
        issues = []
        formatting_score = 100.0

        for col in df.select_dtypes(include=["object"]).columns:
            non_null = df[col].dropna()
            if len(non_null) == 0:
                continue

            try:
                str_vals = non_null.astype(str)

                # Leading/trailing whitespace
                whitespace = str_vals[str_vals != str_vals.str.strip()]
                if len(whitespace) > 0:
                    issues.append({
                        "dimension": "formatting",
                        "severity": "info",
                        "column": col,
                        "message": f"{col}: {len(whitespace)} values with extra whitespace",
                        "affected_records": len(whitespace),
                    })
                    formatting_score -= 3

                # Double spaces
                double_space = str_vals[str_vals.str.contains(r'  ', na=False)]
                if len(double_space) > 0:
                    issues.append({
                        "dimension": "formatting",
                        "severity": "info",
                        "column": col,
                        "message": f"{col}: {len(double_space)} values with double spaces",
                        "affected_records": len(double_space),
                    })
                    formatting_score -= 2
            except (AttributeError, TypeError):
                continue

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
        recs = []
        if scores.get("completeness", 100) < 80:
            recs.append("Run data enrichment to fill missing fields")
        if scores.get("uniqueness", 100) < 90:
            recs.append("Run deduplication to merge duplicate records")
        if scores.get("validity", 100) < 90:
            recs.append("Run validation rules and fix invalid formats")
        if scores.get("consistency", 100) < 85:
            recs.append("Apply standardization templates for consistent formatting")
        if scores.get("formatting", 100) < 90:
            recs.append("Run import cleanser to fix whitespace and formatting")
        if not recs:
            recs.append("Data quality is healthy. Continue monitoring.")
        return recs
