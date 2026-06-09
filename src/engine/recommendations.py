"""AI-powered data quality recommendations — suggest fixes and improvements."""

from __future__ import annotations

import pandas as pd


def generate_recommendations(df: pd.DataFrame) -> list[dict]:
    """Analyze a DataFrame and generate actionable data quality recommendations."""
    recommendations = []
    priority_counter = {"critical": 0, "high": 0, "medium": 0, "low": 0}

    # 1. Completeness issues
    for col in df.columns:
        null_rate = df[col].isna().mean()
        if null_rate > 0.5:
            recommendations.append({
                "category": "completeness",
                "priority": "critical",
                "field": col,
                "issue": f"{col} is {null_rate:.0%} empty",
                "recommendation": f"Consider enriching '{col}' via waterfall providers or removing if non-essential",
                "impact": "high",
                "auto_fixable": False,
            })
            priority_counter["critical"] += 1
        elif null_rate > 0.2:
            recommendations.append({
                "category": "completeness",
                "priority": "medium",
                "field": col,
                "issue": f"{col} is {null_rate:.0%} empty",
                "recommendation": f"Run enrichment to fill '{col}' — currently missing {int(null_rate * len(df))} values",
                "impact": "medium",
                "auto_fixable": True,
            })
            priority_counter["medium"] += 1

    # 2. Duplicate detection
    exact_dupes = df.duplicated().sum()
    if exact_dupes > 0:
        recommendations.append({
            "category": "uniqueness",
            "priority": "high",
            "issue": f"{exact_dupes} exact duplicate rows detected",
            "recommendation": "Run deduplication — these are identical records wasting space",
            "impact": "high",
            "auto_fixable": True,
        })
        priority_counter["high"] += 1

    # Field-level duplicates
    for col in df.columns:
        if any(k in col.lower() for k in ["email", "phone", "id"]):
            non_null = df[col].dropna()
            dupe_rate = non_null.duplicated().mean() if len(non_null) > 0 else 0
            if dupe_rate > 0.05:
                recommendations.append({
                    "category": "uniqueness",
                    "priority": "high",
                    "field": col,
                    "issue": f"{col} has {dupe_rate:.0%} duplicate values",
                    "recommendation": f"Run deduplication on '{col}' — likely duplicate records",
                    "impact": "high",
                    "auto_fixable": True,
                })
                priority_counter["high"] += 1

    # 3. Format issues
    for col in df.columns:
        if "email" in col.lower():
            non_null = df[col].dropna().astype(str)
            # Check for missing @ symbol
            no_at = non_null[~non_null.str.contains("@", na=False)]
            if len(no_at) > 0:
                recommendations.append({
                    "category": "validity",
                    "priority": "high",
                    "field": col,
                    "issue": f"{len(no_at)} values in {col} are not valid emails (missing @)",
                    "recommendation": "Run email validation to flag/remove invalid entries",
                    "impact": "high",
                    "auto_fixable": True,
                })
                priority_counter["high"] += 1

            # Mixed case
            mixed_case = non_null[non_null != non_null.str.lower()]
            if len(mixed_case) > 0:
                recommendations.append({
                    "category": "consistency",
                    "priority": "low",
                    "field": col,
                    "issue": f"{len(mixed_case)} emails have mixed casing",
                    "recommendation": "Run normalization to lowercase all emails",
                    "impact": "low",
                    "auto_fixable": True,
                })
                priority_counter["low"] += 1

    # 4. Whitespace issues
    for col in df.columns:
        if df[col].dtype == "object":
            non_null = df[col].dropna().astype(str)
            leading_trailing = non_null[non_null != non_null.str.strip()]
            if len(leading_trailing) > 5:
                recommendations.append({
                    "category": "consistency",
                    "priority": "medium",
                    "field": col,
                    "issue": f"{len(leading_trailing)} values in {col} have leading/trailing whitespace",
                    "recommendation": "Run bulk transform 'trim' on this field",
                    "impact": "medium",
                    "auto_fixable": True,
                })
                priority_counter["medium"] += 1

    # 5. Constant columns (no information value)
    for col in df.columns:
        if df[col].nunique() <= 1 and len(df) > 10:
            recommendations.append({
                "category": "relevance",
                "priority": "low",
                "field": col,
                "issue": f"{col} contains only one value — adds no information",
                "recommendation": "Consider removing this column to reduce noise",
                "impact": "low",
                "auto_fixable": True,
            })
            priority_counter["low"] += 1

    # 6. High cardinality strings (likely IDs)
    for col in df.columns:
        if df[col].dtype == "object" and df[col].nunique() == len(df) and len(df) > 10:
            if not any(k in col.lower() for k in ["id", "email", "url", "link"]):
                recommendations.append({
                    "category": "structure",
                    "priority": "low",
                    "field": col,
                    "issue": f"{col} has all unique values — may be an ID column",
                    "recommendation": "Consider if this should be treated as an identifier rather than a feature",
                    "impact": "low",
                    "auto_fixable": False,
                })
                priority_counter["low"] += 1

    # 7. Missing enrichment opportunities
    has_email = any("email" in c.lower() for c in df.columns)
    has_domain = any("domain" in c.lower() for c in df.columns)
    has_company = any("company" in c.lower() for c in df.columns)
    has_industry = any("industry" in c.lower() for c in df.columns)
    has_employees = any("employee" in c.lower() for c in df.columns)

    if has_email and not has_domain:
        recommendations.append({
            "category": "enrichment",
            "priority": "high",
            "issue": "Email addresses exist but no domain column",
            "recommendation": "Run normalization to extract domains from emails — enables company-level analysis",
            "impact": "high",
            "auto_fixable": True,
        })
        priority_counter["high"] += 1

    if has_company and not has_industry:
        recommendations.append({
            "category": "enrichment",
            "priority": "medium",
            "issue": "Company names exist but no industry classification",
            "recommendation": "Run enrichment to add industry from website/Wikidata, or use AI classification",
            "impact": "medium",
            "auto_fixable": True,
        })
        priority_counter["medium"] += 1

    if has_company and not has_employees:
        recommendations.append({
            "category": "enrichment",
            "priority": "medium",
            "issue": "Company names exist but no employee count",
            "recommendation": "Run enrichment to add headcount — critical for ICP scoring",
            "impact": "medium",
            "auto_fixable": True,
        })
        priority_counter["medium"] += 1

    # 8. Stale data check
    date_cols = [c for c in df.columns if any(k in c.lower() for k in ["date", "updated", "created", "modified"])]
    for col in date_cols:
        dates = pd.to_datetime(df[col], errors="coerce")
        valid_dates = dates.dropna()
        if len(valid_dates) > 0:
            median_age = (pd.Timestamp.now() - valid_dates.median()).days
            if median_age > 180:
                recommendations.append({
                    "category": "freshness",
                    "priority": "high",
                    "field": col,
                    "issue": f"Median record age is {median_age} days — data may be stale",
                    "recommendation": "Run scheduled re-enrichment to refresh stale records",
                    "impact": "high",
                    "auto_fixable": True,
                })
                priority_counter["high"] += 1

    # Sort by priority
    priority_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
    recommendations.sort(key=lambda r: priority_order.get(r["priority"], 9))

    return recommendations


def generate_quality_score(recommendations: list[dict]) -> dict:
    """Generate an overall quality assessment from recommendations."""
    if not recommendations:
        return {"score": 100, "grade": "A", "issues": 0}

    # Weighted scoring
    weights = {"critical": 20, "high": 10, "medium": 5, "low": 2}
    total_penalty = sum(weights.get(r["priority"], 0) for r in recommendations)
    score = max(0, 100 - total_penalty)

    if score >= 90:
        grade = "A"
    elif score >= 75:
        grade = "B"
    elif score >= 60:
        grade = "C"
    elif score >= 40:
        grade = "D"
    else:
        grade = "F"

    auto_fixable = sum(1 for r in recommendations if r.get("auto_fixable"))

    return {
        "score": score,
        "grade": grade,
        "issues": len(recommendations),
        "auto_fixable": auto_fixable,
        "by_category": _count_by(recommendations, "category"),
        "by_priority": _count_by(recommendations, "priority"),
    }


def _count_by(items: list[dict], key: str) -> dict:
    counts = {}
    for item in items:
        val = item.get(key, "unknown")
        counts[val] = counts.get(val, 0) + 1
    return counts
