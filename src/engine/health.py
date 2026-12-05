"""Data health score: one 0-100 number for a list, with the parts it is made of.

A part that has not been measured is reported as ``None`` and listed under
``not_measured``. It is left out of the overall score (the other weights are
scaled up to fill the gap) instead of being given a made-up default.
"""

from __future__ import annotations

import pandas as pd

from engine import columns as cols

WEIGHTS = {
    "completeness": 0.25,
    "validity": 0.25,
    "uniqueness": 0.20,
    "freshness": 0.15,
    "compliance": 0.15,
}
FRESH_DAYS = 90

_HOW_TO_MEASURE = {
    "validity": "run Validate (emails) or Phone",
    "uniqueness": "needs an email or phone column",
    "freshness": "needs a last-modified or created date column",
    "compliance": "run the Compliance scan",
    "completeness": "needs at least one data column",
}


def _is_true(value) -> bool:
    return value is True or str(value).strip().lower() == "true"


def compute_health_score(df: pd.DataFrame, validation_results: dict = None, compliance_report: dict = None) -> dict:
    """Compute a single 0-100 data health score with dimensional breakdown.

    Components:
    - Completeness (25%): Average fill rate across the columns that came with the data
    - Validity (25%): Share of checked emails and phone numbers that passed
    - Uniqueness (20%): Inverse duplicate rate on email and phone
    - Freshness (15%): Share of records touched in the last 90 days
    - Compliance (15%): Inverse of compliance risk score
    """
    scores: dict = {}
    total = len(df)

    # 1. Completeness: average fill rate over source columns
    source = [c for c in cols.source_columns(df) if not str(c).startswith(("icp_", "gdpr_", "ccpa_", "decay_"))
              and c != "score_reasons"]
    if total and source:
        fill_rates = [df[c].map(cols.is_filled).sum() / total for c in source]
        scores["completeness"] = round(float(sum(fill_rates) / len(fill_rates) * 100), 1)
    else:
        scores["completeness"] = None

    # 2. Validity: from validation rules when given, else from the email and phone checks
    validity = None
    if validation_results and validation_results.get("overall_score") is not None:
        validity = float(validation_results["overall_score"])
    else:
        checked = 0
        passed = 0
        if "email_category" in df.columns:
            categories = df["email_category"].map(lambda v: cols.text(v).lower())
            has_email = categories[(categories != "") & (categories != "missing")]
            checked += len(has_email)
            passed += int((~has_email.isin(["invalid", "disposable"])).sum())
        for col in df.columns:
            if str(col).lower().endswith("_valid") and "phone" in str(col).lower():
                answered = df[col][df[col].map(cols.is_filled)]
                checked += len(answered)
                passed += int(answered.map(_is_true).sum())
        if checked:
            validity = passed / checked * 100
    scores["validity"] = round(float(validity), 1) if validity is not None else None

    # 3. Uniqueness: duplicate values in identity fields only (email, phone).
    # Domains are left out: many people share one company domain.
    key_fields = []
    email_col = cols.primary_email_column(df)
    if email_col:
        key_fields.append(email_col)
    for col in cols.phone_columns(df):
        key_fields.append(f"{col}_e164" if f"{col}_e164" in df.columns else col)

    unique_rates = []
    for col in key_fields:
        values = df[col].map(lambda v: cols.text(v).lower())
        values = values[values != ""]
        if len(values) > 0:
            unique_rates.append(1 - values.duplicated().sum() / len(values))
    scores["uniqueness"] = round(float(sum(unique_rates) / len(unique_rates) * 100), 1) if unique_rates else None

    # 4. Freshness: from decay monitoring, else straight from the date column
    freshness = None
    if total and "decay_risk" in df.columns:
        freshness = df["decay_risk"].isin(["low", "medium"]).sum() / total * 100
    elif total:
        date_col = cols.date_column(df)
        if date_col:
            dates = cols.parse_dates(df[date_col])
            if dates.notna().any():
                days_old = (pd.Timestamp.now() - dates).dt.days
                freshness = (days_old < FRESH_DAYS).sum() / total * 100
    scores["freshness"] = round(float(freshness), 1) if freshness is not None else None

    # 5. Compliance
    if compliance_report and compliance_report.get("compliance_risk_score") is not None:
        scores["compliance"] = round(max(0.0, 100 - float(compliance_report["compliance_risk_score"])), 1)
    else:
        scores["compliance"] = None

    measured = [k for k in WEIGHTS if scores[k] is not None]
    not_measured = [k for k in WEIGHTS if scores[k] is None]
    scores["measured"] = measured
    scores["not_measured"] = {k: _HOW_TO_MEASURE[k] for k in not_measured}

    if not total or not measured:
        scores["overall"] = 0.0
        scores["grade"] = "N/A"
        scores["issues"] = [{"severity": "high", "dimension": "completeness",
                             "message": "No records to score" if not total else "Nothing could be measured"}]
        scores["issue_count"] = 1
        return scores

    # Weighted composite over the parts that were measured
    weight_sum = sum(WEIGHTS[k] for k in measured)
    composite = sum(scores[k] * WEIGHTS[k] for k in measured) / weight_sum
    scores["overall"] = round(float(composite), 1)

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
    if scores["completeness"] is not None and scores["completeness"] < 70:
        issues.append({"severity": "high", "message": f"Low data completeness ({scores['completeness']}%)", "dimension": "completeness"})
    if scores["validity"] is not None and scores["validity"] < 70:
        issues.append({"severity": "high", "message": f"Many invalid values ({100-scores['validity']:.0f}% of checked emails and phones failing)", "dimension": "validity"})
    if scores["uniqueness"] is not None and scores["uniqueness"] < 85:
        issues.append({"severity": "medium", "message": f"Duplicate records detected ({100-scores['uniqueness']:.0f}% duplicates)", "dimension": "uniqueness"})
    if scores["freshness"] is not None and scores["freshness"] < 60:
        issues.append({"severity": "medium", "message": f"Stale data ({100-scores['freshness']:.0f}% records older than {FRESH_DAYS} days)", "dimension": "freshness"})
    if scores["compliance"] is not None and scores["compliance"] < 70:
        issues.append({"severity": "high", "message": f"Compliance risks detected (risk score: {100-scores['compliance']:.0f})", "dimension": "compliance"})

    scores["issues"] = issues
    scores["issue_count"] = len(issues)

    return scores
