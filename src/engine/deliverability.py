"""Email deliverability dashboard — bounce rates, domain health, risk scoring."""

from __future__ import annotations

from datetime import datetime

import pandas as pd


def analyze_deliverability(df: pd.DataFrame) -> dict:
    """Generate a comprehensive deliverability analysis."""
    # Find email-related columns
    email_col = _find_col(df, "email")
    category_col = _find_col(df, "email_category") or _find_col(df, "category")
    score_col = _find_col(df, "deliverability") or _find_col(df, "email_score")
    domain_col = _find_col(df, "domain")

    report = {
        "total_records": len(df),
        "analyzed_at": datetime.now().isoformat(),
    }

    # Category distribution
    if category_col and category_col in df.columns:
        cats = df[category_col].value_counts().to_dict()
        total_categorized = sum(cats.values())
        report["categories"] = {str(k): v for k, v in cats.items()}
        report["valid_rate"] = round(cats.get("valid", 0) / total_categorized, 3) if total_categorized > 0 else 0
        report["invalid_rate"] = round(cats.get("invalid", 0) / total_categorized, 3) if total_categorized > 0 else 0
        report["risky_rate"] = round(
            (cats.get("risky", 0) + cats.get("catch_all", 0) + cats.get("role_based", 0)) / total_categorized, 3
        ) if total_categorized > 0 else 0

    # Deliverability score stats
    if score_col and score_col in df.columns:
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
    if domain_col and domain_col in df.columns:
        domain_health = _analyze_domains(df, domain_col, category_col, score_col)
        report["domain_analysis"] = domain_health

    # Risk segments
    report["risk_segments"] = _segment_by_risk(df, category_col, score_col)

    # Recommendations
    report["recommendations"] = _generate_deliverability_recs(report)

    return report


def _analyze_domains(df: pd.DataFrame, domain_col: str,
                     category_col: str | None, score_col: str | None) -> dict:
    """Analyze deliverability per domain."""
    domains = df[domain_col].dropna()
    unique_domains = domains.nunique()

    # Top domains by volume
    top_domains = domains.value_counts().head(10).to_dict()

    # Domain health (if category available)
    domain_health = []
    if category_col and category_col in df.columns:
        for domain in domains.value_counts().head(20).index:
            subset = df[df[domain_col] == domain]
            total = len(subset)
            valid = int((subset[category_col] == "valid").sum()) if category_col in subset.columns else 0
            invalid = int((subset[category_col] == "invalid").sum()) if category_col in subset.columns else 0

            domain_health.append({
                "domain": str(domain),
                "total": total,
                "valid": valid,
                "invalid": invalid,
                "health_rate": round(valid / total, 3) if total > 0 else 0,
            })

    return {
        "unique_domains": unique_domains,
        "top_domains": {str(k): v for k, v in top_domains.items()},
        "domain_health": domain_health[:10],
    }


def _segment_by_risk(df: pd.DataFrame, category_col: str | None,
                     score_col: str | None) -> dict:
    """Segment records by deliverability risk."""
    segments = {"safe_to_send": 0, "review_needed": 0, "do_not_send": 0, "unknown": 0}

    if category_col and category_col in df.columns:
        for _, row in df.iterrows():
            cat = str(row.get(category_col, "")).lower()
            if cat == "valid":
                segments["safe_to_send"] += 1
            elif cat in ("invalid", "disposable"):
                segments["do_not_send"] += 1
            elif cat in ("risky", "catch_all", "role_based"):
                segments["review_needed"] += 1
            else:
                segments["unknown"] += 1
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
        recs.append(f"Email validity rate is {valid_rate:.0%} — clean list before sending to protect sender reputation")

    invalid_rate = report.get("invalid_rate", 0)
    if invalid_rate > 0.1:
        recs.append(f"Remove {invalid_rate:.0%} invalid emails immediately — these will hard bounce")

    risky_rate = report.get("risky_rate", 0)
    if risky_rate > 0.15:
        recs.append(f"{risky_rate:.0%} of emails are risky — verify catch-all domains before bulk sending")

    score_stats = report.get("score_stats", {})
    if score_stats.get("below_threshold", 0) > 0:
        recs.append(f"{score_stats['below_threshold']} records have low deliverability scores — suppress or re-verify")

    if not recs:
        recs.append("Deliverability looks healthy — continue monitoring for drift")

    return recs


def _find_col(df: pd.DataFrame, keyword: str) -> str | None:
    for col in df.columns:
        if keyword in col.lower():
            return col
    return None
