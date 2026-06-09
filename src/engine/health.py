"""Data health score — single-number database quality assessment with trend tracking."""

from __future__ import annotations

import pandas as pd


def compute_health_score(df: pd.DataFrame, validation_results: dict = None, compliance_report: dict = None) -> dict:
    """Compute a single 0-100 data health score with dimensional breakdown.

    Components:
    - Completeness (25%): Average fill rate across all columns
    - Validity (25%): Percentage of values passing format rules
    - Uniqueness (20%): Inverse duplicate rate
    - Freshness (15%): Percentage of records not stale
    - Compliance (15%): Inverse of compliance risk score
    """
    scores = {}
    total = len(df)

    # 1. Completeness — average fill rate
    fill_rates = []
    for col in df.columns:
        # Skip computed/metadata columns
        if any(k in col.lower() for k in ["_normalized", "_canonical", "_clean", "_e164",
               "tier", "composite", "completeness", "consistency", "connectedness",
               "currentness", "icp_", "gdpr_", "ccpa_", "decay_", "email_category",
               "deliverability", "is_role", "is_disposable", "has_mx", "seniority",
               "business_function", "phone_type", "phone_valid"]):
            continue
        filled = df[col].notna().sum()
        fill_rates.append(filled / total if total > 0 else 0)

    completeness = sum(fill_rates) / len(fill_rates) * 100 if fill_rates else 0
    scores["completeness"] = round(completeness, 1)

    # 2. Validity — from validation results or basic checks
    if validation_results and "overall_score" in validation_results:
        validity = validation_results["overall_score"]
    else:
        # Quick validity: check email format, phone format
        valid_checks = 0
        valid_pass = 0
        for col in df.columns:
            if "email_category" in col.lower():
                valid_checks += total
                # Count "valid" and "unknown"/"unverified" as passing (only "invalid"/"disposable" fail)
                valid_pass += int((~df[col].isin(["invalid", "disposable"])).sum())
            elif "phone_valid" in col.lower():
                valid_checks += total
                # Handle both bool and object dtypes
                valid_pass += int(df[col].apply(lambda x: x is True or str(x).lower() == "true").sum())

        validity = (valid_pass / valid_checks * 100) if valid_checks > 0 else 85  # Default high if no validation run yet

    scores["validity"] = round(validity, 1)

    # 3. Uniqueness — check for duplicate values in identity fields only
    # Only check columns that should be truly unique per record (email, phone)
    # Exclude domain columns since multiple people can share a company domain
    key_fields = [c for c in df.columns if c.lower() in ("email", "email_normalized", "phone", "phone_e164")]

    dup_rates = []
    for col in key_fields:
        non_null = df[col].dropna()
        non_null = non_null[non_null.astype(str).str.strip() != ""]
        if len(non_null) > 0:
            dup_rate = non_null.duplicated().sum() / len(non_null)
            dup_rates.append(1 - dup_rate)

    uniqueness = (sum(dup_rates) / len(dup_rates) * 100) if dup_rates else 95
    scores["uniqueness"] = round(uniqueness, 1)

    # 4. Freshness — from decay monitoring
    if "decay_risk" in df.columns:
        non_stale = df[df["decay_risk"].isin(["low", "medium"])].shape[0]
        freshness = (non_stale / total * 100) if total > 0 else 50
    elif any("last_modified" in c.lower() or "created_at" in c.lower() for c in df.columns):
        date_cols = [c for c in df.columns if "last_modified" in c.lower() or "created_at" in c.lower()]
        if date_cols:
            try:
                dates = pd.to_datetime(df[date_cols[0]], errors="coerce")
                days_old = (pd.Timestamp.now() - dates).dt.days
                fresh = (days_old < 90).sum()
                freshness = (fresh / total * 100) if total > 0 else 50
            except Exception:
                freshness = 50
        else:
            freshness = 50
    else:
        freshness = 50  # Unknown

    scores["freshness"] = round(freshness, 1)

    # 5. Compliance
    if compliance_report and "compliance_risk_score" in compliance_report:
        compliance = max(0, 100 - compliance_report["compliance_risk_score"])
    else:
        compliance = 85  # Default safe

    scores["compliance"] = round(compliance, 1)

    # Weighted composite
    weights = {
        "completeness": 0.25,
        "validity": 0.25,
        "uniqueness": 0.20,
        "freshness": 0.15,
        "compliance": 0.15,
    }

    composite = sum(scores[k] * weights[k] for k in weights)
    scores["overall"] = round(composite, 1)

    # Grade
    if composite >= 90:
        scores["grade"] = "A"
    elif composite >= 80:
        scores["grade"] = "B"
    elif composite >= 70:
        scores["grade"] = "C"
    elif composite >= 60:
        scores["grade"] = "D"
    else:
        scores["grade"] = "F"

    # Issue summary
    issues = []
    if scores["completeness"] < 70:
        issues.append({"severity": "high", "message": f"Low data completeness ({scores['completeness']}%)", "dimension": "completeness"})
    if scores["validity"] < 70:
        issues.append({"severity": "high", "message": f"Many invalid records ({100-scores['validity']:.0f}% failing)", "dimension": "validity"})
    if scores["uniqueness"] < 85:
        issues.append({"severity": "medium", "message": f"Duplicate records detected ({100-scores['uniqueness']:.0f}% duplicates)", "dimension": "uniqueness"})
    if scores["freshness"] < 60:
        issues.append({"severity": "medium", "message": f"Stale data ({100-scores['freshness']:.0f}% records older than 90 days)", "dimension": "freshness"})
    if scores["compliance"] < 70:
        issues.append({"severity": "high", "message": f"Compliance risks detected (risk score: {100-scores['compliance']:.0f})", "dimension": "compliance"})

    scores["issues"] = issues
    scores["issue_count"] = len(issues)

    return scores
