"""Email deliverability summary: category mix, domain breakdown and send segments.

This module measures nothing itself. It adds up the ``email_category`` and
``deliverability_score`` columns that the validation stage has already
written. There is no bounce rate here: no mail is sent and none is tracked.
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd

from engine import columns as cols

# Category names as the validation stage writes them, in one spelling
# ("catch-all", "Catch All" and "catch_all" are the same thing).
SAFE = {"valid"}
BLOCK = {"invalid", "disposable"}
REVIEW = {"risky", "catch_all", "role_based"}


def _category_key(value) -> str:
    """One spelling per category. Missing gives ""."""
    return cols.text(value).lower().replace("-", "_").replace(" ", "_")


def _named(df: pd.DataFrame, names: list[str]) -> str | None:
    by_name = {str(c).lower(): c for c in reversed(list(df.columns))}
    for name in names:
        if name in by_name:
            return by_name[name]
    return None


def _category_column(df: pd.DataFrame) -> str | None:
    found = _named(df, ["email_category", "category"])
    if found:
        return found
    for col in df.columns:
        lower = str(col).lower()
        if "email" in lower and "category" in lower:
            return col
    return None


def _score_column(df: pd.DataFrame) -> str | None:
    found = _named(df, ["deliverability_score", "email_score", "deliverability"])
    if found:
        return found
    for col in df.columns:
        lower = str(col).lower()
        if ("deliverability" in lower or "email_score" in lower) and pd.api.types.is_numeric_dtype(df[col]):
            return col
    return None


def _email_domains(df: pd.DataFrame) -> pd.Series | None:
    """The mail domain per row: an existing domain column, else the part after "@"."""
    domain_col = _named(df, ["email_domain", "domain"])
    if domain_col:
        return df[domain_col].map(lambda v: cols.text(v).lower() or None)
    email_col = cols.primary_email_column(df)
    if not email_col:
        return None
    return df[email_col].map(
        lambda v: cols.text(v).rsplit("@", 1)[1].lower() if "@" in cols.text(v) else None
    )


def analyze_deliverability(df: pd.DataFrame) -> dict:
    """Summarise the email categories and scores already in the data.

    Rates are shares of the rows that have a category. Nothing is verified
    here: run the validation stage first.
    """
    category_col = _category_column(df)
    score_col = _score_column(df)

    report = {
        "total_records": len(df),
        "analyzed_at": datetime.now().isoformat(),
    }

    categories = df[category_col].map(_category_key) if category_col else None

    # Category distribution
    if categories is not None:
        cats = df[category_col].dropna().map(cols.text)
        report["categories"] = {str(k): int(v) for k, v in cats[cats != ""].value_counts().items()}
        known = categories[categories != ""]
        total_categorized = len(known)

        def rate(names: set) -> float:
            return round(int(known.isin(names).sum()) / total_categorized, 3) if total_categorized > 0 else 0

        report["valid_rate"] = rate(SAFE)
        report["invalid_rate"] = rate({"invalid"})
        report["risky_rate"] = rate(REVIEW)

    # Deliverability score stats
    if score_col:
        scores = pd.to_numeric(df[score_col], errors="coerce").dropna()
        if len(scores) > 0:
            report["score_stats"] = {
                "mean": round(float(scores.mean()), 3),
                "median": round(float(scores.median()), 3),
                "min": round(float(scores.min()), 3),
                "max": round(float(scores.max()), 3),
                "below_threshold": int((scores < 0.5).sum()),
            }

    # Domain-level analysis
    domains = _email_domains(df)
    if domains is not None and domains.notna().any():
        report["domain_analysis"] = _analyze_domains(domains, categories)

    # Risk segments
    report["risk_segments"] = _segment_by_risk(df, category_col, score_col)

    # Recommendations
    report["recommendations"] = _generate_deliverability_recs(report)

    return report


def _analyze_domains(domains: pd.Series, categories: pd.Series | None) -> dict:
    """Count records per mail domain, with the valid and invalid share when categories exist."""
    filled = domains.dropna()
    counts = filled.value_counts()

    domain_health = []
    if categories is not None:
        for domain in counts.head(10).index:
            subset = categories[(domains == domain).to_numpy()]
            total = len(subset)
            valid = int(subset.isin(SAFE).sum())
            invalid = int((subset == "invalid").sum())
            domain_health.append({
                "domain": str(domain),
                "total": total,
                "valid": valid,
                "invalid": invalid,
                "health_rate": round(valid / total, 3) if total > 0 else 0,
            })

    return {
        "unique_domains": int(filled.nunique()),
        "top_domains": {str(k): int(v) for k, v in counts.head(10).items()},
        "domain_health": domain_health,
    }


def _segment_by_risk(df: pd.DataFrame, category_col: str | None,
                     score_col: str | None) -> dict:
    """Segment records by deliverability risk."""
    segments = {"safe_to_send": 0, "review_needed": 0, "do_not_send": 0, "unknown": 0}

    if category_col and category_col in df.columns:
        categories = df[category_col].map(_category_key)
        segments["safe_to_send"] = int(categories.isin(SAFE).sum())
        segments["do_not_send"] = int(categories.isin(BLOCK).sum())
        segments["review_needed"] = int(categories.isin(REVIEW).sum())
        segments["unknown"] = len(df) - sum(segments.values())
    elif score_col and score_col in df.columns:
        scores = pd.to_numeric(df[score_col], errors="coerce")
        segments["safe_to_send"] = int((scores >= 0.7).sum())
        segments["review_needed"] = int(((scores >= 0.3) & (scores < 0.7)).sum())
        segments["do_not_send"] = int((scores < 0.3).sum())
        segments["unknown"] = int(scores.isna().sum())

    total = sum(segments.values())
    return {
        "counts": segments,
        "rates": {k: round(v / total, 3) if total > 0 else 0 for k, v in segments.items()},
        "sendable_rate": round(segments["safe_to_send"] / total, 3) if total > 0 else 0,
    }


def _generate_deliverability_recs(report: dict) -> list[str]:
    """Generate recommendations based on deliverability analysis."""
    recs = []

    valid_rate = report.get("valid_rate", 1)
    if valid_rate < 0.8:
        recs.append(f"Email validity rate is {valid_rate:.0%}. Clean the list before sending to protect sender reputation")

    invalid_rate = report.get("invalid_rate", 0)
    if invalid_rate > 0.1:
        recs.append(f"Remove the {invalid_rate:.0%} invalid emails before sending. These are likely to hard bounce")

    risky_rate = report.get("risky_rate", 0)
    if risky_rate > 0.15:
        recs.append(f"{risky_rate:.0%} of emails are risky. Verify catch-all domains before bulk sending")

    score_stats = report.get("score_stats", {})
    if score_stats.get("below_threshold", 0) > 0:
        recs.append(f"{score_stats['below_threshold']} records have low deliverability scores. Suppress or re-verify them")

    if "valid_rate" not in report and "score_stats" not in report:
        recs.append("No email category or deliverability score column found. Run email validation first")
    elif not recs:
        recs.append("No deliverability problem found in the validation results")

    return recs


def _find_col(df: pd.DataFrame, keyword: str) -> str | None:
    """Exact column name lookup (case ignored). Kept for callers of the old helper."""
    return _named(df, [keyword.lower()])
