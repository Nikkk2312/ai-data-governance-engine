"""Rule-based data quality recommendations: suggest fixes and improvements.

Every recommendation comes from a fixed check on the data (empty fields,
duplicates, formats, whitespace, stale dates). No model is called.
"""

from __future__ import annotations

import re

import pandas as pd

from engine.columns import (
    company_columns,
    email_columns,
    is_derived,
    is_text_column,
    parse_dates,
    person_name_columns,
    phone_columns,
)

# Columns that identify a record. Repeated values in them point to duplicate records.
# Keys that point at another record ("account_id", "owner_id") repeat by design and are not listed.
_RECORD_ID_NAMES = {
    "id", "record_id", "recordid", "contact_id", "contactid", "lead_id", "leadid", "person_id",
    "row_id", "external_id", "uuid", "guid",
}

# Words that mark a column as a date when they stand as a whole word in its name
_DATE_WORDS = {
    "date", "updated", "created", "modified", "createddate", "modifieddate", "lastmodifieddate",
    "updateddate", "timestamp",
}


def _words(name) -> list[str]:
    """The whole words in a column name: 'updated_at' gives ['updated', 'at']."""
    return [w for w in re.split(r"[^a-z0-9]+", str(name).lower()) if w]


def _is_date_column(df: pd.DataFrame, col) -> bool:
    """True when the column name says "date" as a whole word and the column is not numeric.

    "candidate_id" is not a date column, and a column of whole numbers is never
    read as timestamps.
    """
    if is_derived(col) or isinstance(df[col], pd.DataFrame):
        return False
    words = _words(col)
    if not (set(words) & _DATE_WORDS) and words[-1:] != ["at"]:
        return False
    return not pd.api.types.is_numeric_dtype(df[col].dtype)


def generate_recommendations(df: pd.DataFrame) -> list[dict]:
    """Analyze a DataFrame and generate actionable data quality recommendations."""
    recommendations = []
    priority_counter = {"critical": 0, "high": 0, "medium": 0, "low": 0}

    # Columns that came with the data. Columns this engine added (categories,
    # scores, flags) are results, not input to judge.
    columns = [c for c in df.columns if not is_derived(c) and not isinstance(df[c], pd.DataFrame)]
    emails = [c for c in email_columns(df) if c in columns]
    phones = [c for c in phone_columns(df) if c in columns]
    record_ids = [c for c in columns if str(c).lower() in _RECORD_ID_NAMES]
    total = len(df)

    # 1. Completeness issues
    for col in columns:
        null_rate = float(df[col].isna().mean()) if total > 0 else 0.0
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
                "recommendation": f"Run enrichment to fill '{col}': currently missing {int(df[col].isna().sum())} values",
                "impact": "medium",
                "auto_fixable": True,
            })
            priority_counter["medium"] += 1

    # 2. Duplicate detection
    exact_dupes = int(df.duplicated().sum()) if len(df.columns) > 0 else 0
    if exact_dupes > 0:
        recommendations.append({
            "category": "uniqueness",
            "priority": "high",
            "issue": f"{exact_dupes} exact duplicate rows detected",
            "recommendation": "Run deduplication: these are identical records wasting space",
            "impact": "high",
            "auto_fixable": True,
        })
        priority_counter["high"] += 1

    # Field-level duplicates (email, phone and record id columns only)
    for col in emails + phones + record_ids:
        non_null = df[col].dropna()
        if col in emails:
            non_null = non_null.astype(str).str.strip().str.lower()
        dupe_rate = float(non_null.duplicated().mean()) if len(non_null) > 0 else 0.0
        if dupe_rate > 0.05:
            recommendations.append({
                "category": "uniqueness",
                "priority": "high",
                "field": col,
                "issue": f"{col} has {dupe_rate:.0%} duplicate values",
                "recommendation": f"Run deduplication on '{col}': likely duplicate records",
                "impact": "high",
                "auto_fixable": True,
            })
            priority_counter["high"] += 1

    # 3. Format issues
    for col in emails:
        non_null = df[col].dropna().astype(str)
        # Check for missing @ symbol
        no_at = non_null[~non_null.str.contains("@", na=False, regex=False)]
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
    for col in columns:
        if is_text_column(df[col]):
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
    for col in columns:
        try:
            distinct = df[col].nunique()
        except TypeError:  # unhashable values such as lists
            continue
        if distinct <= 1 and total > 10:
            recommendations.append({
                "category": "relevance",
                "priority": "low",
                "field": col,
                "issue": f"{col} contains only one value, so it adds no information",
                "recommendation": "Consider removing this column to reduce noise",
                "impact": "low",
                "auto_fixable": True,
            })
            priority_counter["low"] += 1

    # 6. High cardinality strings (likely IDs)
    known_unique = set(emails) | set(phones) | set(record_ids) | set(person_name_columns(df))
    for col in columns:
        if col in known_unique or not is_text_column(df[col]) or total <= 10:
            continue
        lower = str(col).lower()
        if any(k in lower for k in ["email", "url", "link", "website", "name"]) or "id" in _words(col):
            continue
        try:
            all_unique = df[col].nunique() == total
        except TypeError:
            continue
        if all_unique:
            recommendations.append({
                "category": "structure",
                "priority": "low",
                "field": col,
                "issue": f"{col} has all unique values and may be an ID column",
                "recommendation": "Consider if this should be treated as an identifier rather than a feature",
                "impact": "low",
                "auto_fixable": False,
            })
            priority_counter["low"] += 1

    # 7. Missing enrichment opportunities
    names = [str(c).lower() for c in df.columns]
    has_email = bool(emails)
    has_domain = any("domain" in c or "website" in c for c in names)
    has_company = bool(company_columns(df))
    has_industry = any("industry" in c for c in names)
    has_employees = any("employee" in c or "headcount" in c for c in names)

    if has_email and not has_domain:
        recommendations.append({
            "category": "enrichment",
            "priority": "high",
            "issue": "Email addresses exist but no domain column",
            "recommendation": "Run normalization to extract domains from emails. This enables company-level analysis",
            "impact": "high",
            "auto_fixable": True,
        })
        priority_counter["high"] += 1

    if has_company and not has_industry:
        recommendations.append({
            "category": "enrichment",
            "priority": "medium",
            "issue": "Company names exist but no industry classification",
            "recommendation": "Run enrichment to add industry from the company website or Wikidata, "
                              "or use the industry classifier",
            "impact": "medium",
            "auto_fixable": True,
        })
        priority_counter["medium"] += 1

    if has_company and not has_employees:
        recommendations.append({
            "category": "enrichment",
            "priority": "medium",
            "issue": "Company names exist but no employee count",
            "recommendation": "Run enrichment to add headcount, which ICP scoring relies on",
            "impact": "medium",
            "auto_fixable": True,
        })
        priority_counter["medium"] += 1

    # 8. Stale data check
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    for col in [c for c in columns if _is_date_column(df, c)]:
        filled = df[col].dropna()
        valid_dates = parse_dates(filled).dropna()
        # A column where most values do not read as dates is not a date column
        if len(valid_dates) == 0 or len(valid_dates) < len(filled) / 2:
            continue
        median_age = int((now - valid_dates.median()).days)
        if median_age > 180:
            recommendations.append({
                "category": "freshness",
                "priority": "high",
                "field": col,
                "issue": f"Median record age is {median_age} days, so the data may be stale",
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
