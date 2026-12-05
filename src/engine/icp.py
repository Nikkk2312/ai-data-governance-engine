"""ICP (Ideal Customer Profile) fit scoring engine: configurable, multi-dimensional.

``icp_score`` is a fraction from 0 to 1 (0.8 and above is Tier A). Seniority and
department are read from the columns the Classify step adds; when those are not
there yet they are worked out from the job title, so this step can run on its own.
"""

from __future__ import annotations

import pandas as pd

from engine import columns as cols
from engine.title_standardization import classify_title, has_keyword


# Default ICP configuration
DEFAULT_ICP = {
    "company_size": {
        "weight": 0.20,
        "ideal_range": [50, 5000],  # employee count
        "scoring": "range",
    },
    "seniority": {
        "weight": 0.25,
        "ideal_values": ["C-Level", "VP", "Director"],
        "partial_values": ["Senior", "Manager"],
        "scoring": "categorical",
    },
    "department": {
        "weight": 0.20,
        "ideal_values": ["Sales", "Marketing", "Revenue Operations", "Growth"],
        "partial_values": ["Operations", "Business Development", "Product"],
        "scoring": "categorical",
    },
    "email_quality": {
        "weight": 0.15,
        "scoring": "deliverability",
    },
    "data_completeness": {
        "weight": 0.10,
        "min_fields": 7,
        "scoring": "completeness",
    },
    "domain_presence": {
        "weight": 0.10,
        "scoring": "boolean",
    },
}

ICP_TIERS = {
    "Tier A": {"min_score": 0.80, "label": "Ideal Fit"},
    "Tier B": {"min_score": 0.60, "label": "Good Fit"},
    "Tier C": {"min_score": 0.40, "label": "Moderate Fit"},
    "Tier D": {"min_score": 0.0, "label": "Poor Fit"},
}


ICP_COLUMNS_PREFIX = "icp_"
_EMPLOYEE_COLUMNS = (
    "employees", "employee_count", "num_employees", "number_of_employees", "headcount",
    "company_size", "employee_size", "no_of_employees", "staff_count",
)
_SENIORITY_COLUMNS = ("seniority", "title_seniority", "seniority_level", "management_level", "job_level")
_DEPARTMENT_COLUMNS = ("job_function", "title_department", "department", "function", "business_function")
_INDUSTRY_COLUMNS = ("industry", "sector", "vertical")
_FREE_MAIL = {
    "gmail.com", "googlemail.com", "yahoo.com", "hotmail.com", "outlook.com", "live.com", "aol.com",
    "icloud.com", "me.com", "proton.me", "protonmail.com", "gmx.com", "mail.com", "zoho.com",
}


def _score_range(value, ideal_range: list) -> float:
    """Score a numeric value based on an ideal range."""
    if value is None or not isinstance(value, (int, float)) or value != value:
        return 0.3  # Unknown = neutral-low
    low, high = ideal_range
    if low <= value <= high:
        return 1.0
    elif value < low:
        return max(0.1, 1.0 - (low - value) / low) if low else 0.1
    else:
        return max(0.1, 1.0 - (value - high) / high) if high else 0.1


def _plain(label) -> str:
    return str(label).strip().lower().replace("_", " ").replace("-", " ")


def _score_categorical(value: str | None, ideal: list[str], partial: list[str] = None) -> float:
    """Score a categorical value against ideal and partial matches.

    Spelling differences do not matter: "C-Level", "c-level" and "c_level" are the same.
    """
    if not value or not isinstance(value, str):
        return 0.2
    value_plain = _plain(value)
    if any(_plain(v) == value_plain for v in ideal):
        return 1.0
    if partial and any(_plain(v) == value_plain for v in partial):
        return 0.6
    return 0.2


def _first_filled(row: pd.Series, names: dict[str, str], candidates) -> object | None:
    for name in candidates:
        if name in names and cols.is_filled(row[names[name]]):
            return row[names[name]]
    return None


def _title_of(row: pd.Series, names: dict[str, str]) -> str:
    for name in ("title_standardized", "job_title_standardized", "title", "job_title", "jobtitle",
                 "position", "role", "designation"):
        if name in names and cols.is_filled(row[names[name]]):
            return cols.text(row[names[name]])
    return ""


def score_icp_record(row: pd.Series, icp_config: dict = None) -> dict:
    """Score a single record against ICP criteria."""
    config = icp_config or DEFAULT_ICP
    scores = {}
    total_weight = 0
    weighted_sum = 0
    names = {str(c).lower(): c for c in row.index}
    title = _title_of(row, names)

    for dimension, cfg in config.items():
        weight = cfg.get("weight", 0.1)
        scoring_type = cfg.get("scoring", "boolean")
        score = 0.0

        if scoring_type == "range":
            raw = _first_filled(row, names, _EMPLOYEE_COLUMNS)
            try:
                val = float(str(raw).replace(",", "")) if raw is not None else None
            except (ValueError, TypeError):
                val = None
            score = _score_range(val, cfg.get("ideal_range", [10, 10000]))

        elif scoring_type == "categorical":
            ideal = cfg.get("ideal_values", [])
            partial = cfg.get("partial_values", [])
            if dimension == "seniority":
                value = _first_filled(row, names, _SENIORITY_COLUMNS)
                if value is None and title:
                    value = classify_title(title)["seniority"]
                key = cols.seniority_key(value)
                ideal_keys = {cols.seniority_key(v) for v in ideal}
                partial_keys = {cols.seniority_key(v) for v in partial}
                score = 1.0 if key in ideal_keys else 0.6 if key in partial_keys else 0.2
            elif dimension == "department":
                value = _first_filled(row, names, _DEPARTMENT_COLUMNS)
                if value is None and title:
                    value = classify_title(title)["department"]
                score = _score_categorical(str(value) if value is not None else None, ideal, partial)
                # The title itself may name the function more exactly ("Revenue Operations Manager")
                if score < 1.0 and title and has_keyword(title, ideal):
                    score = 1.0
                elif score < 0.6 and title and has_keyword(title, partial):
                    score = 0.6
            else:
                candidates = _INDUSTRY_COLUMNS if dimension == "industry" else (dimension.lower(),)
                value = _first_filled(row, names, candidates)
                score = _score_categorical(str(value) if value is not None else None, ideal, partial)

        elif scoring_type == "deliverability":
            score = 0.3
            if "deliverability_score" in names and cols.is_filled(row[names["deliverability_score"]]):
                try:
                    score = float(row[names["deliverability_score"]])
                except (ValueError, TypeError):
                    score = 0.3
            elif "email_category" in names and cols.is_filled(row[names["email_category"]]):
                cat = str(row[names["email_category"]]).lower()
                score = {"valid": 1.0, "catch-all": 0.6, "unknown": 0.4, "role-based": 0.3, "invalid": 0.1,
                         "disposable": 0.05, "missing": 0.0}.get(cat, 0.3)

        elif scoring_type == "completeness":
            # Only fields that came with the data count, not the columns this engine adds
            filled = sum(1 for c in row.index if not cols.is_derived(c) and not str(c).startswith(ICP_COLUMNS_PREFIX)
                         and c != "score_reasons" and cols.is_filled(row[c]))
            min_fields = cfg.get("min_fields", 7) or 1
            score = min(1.0, filled / min_fields)

        elif scoring_type == "boolean":
            # Is there a company domain to work with: a website, or a business email domain
            found = any(
                str(c).lower().endswith("_canonical") and cols.is_filled(row[c])
                and cols.text(row[c]).lower() not in _FREE_MAIL
                for c in row.index
            )
            if not found:
                for c in row.index:
                    lower = str(c).lower()
                    if lower in ("website", "domain", "company_domain", "url") and cols.is_filled(row[c]):
                        found = True
                    elif lower in ("email", "email_normalized", "work_email") and "@" in cols.text(row[c]):
                        found = found or cols.text(row[c]).rsplit("@", 1)[1].lower() not in _FREE_MAIL
            score = 1.0 if found else 0.2

        scores[f"icp_{dimension}"] = round(score, 3)
        weighted_sum += score * weight
        total_weight += weight

    composite = weighted_sum / total_weight if total_weight > 0 else 0
    scores["icp_score"] = round(composite, 4)

    # Assign the best tier whose threshold the score meets
    scores["icp_tier"] = "Tier D"
    for tier_name in ["Tier A", "Tier B", "Tier C", "Tier D"]:
        if composite >= ICP_TIERS[tier_name]["min_score"]:
            scores["icp_tier"] = tier_name
            break

    return scores


def score_icp_dataframe(df: pd.DataFrame, icp_config: dict = None) -> pd.DataFrame:
    """Score all records in a DataFrame against ICP criteria.

    Safe to run more than once: earlier ICP columns are replaced, not duplicated.
    """
    df = df.loc[:, ~df.columns.duplicated()]
    df = df.drop(columns=[c for c in df.columns if str(c).startswith(ICP_COLUMNS_PREFIX)]).reset_index(drop=True)
    config = icp_config or DEFAULT_ICP

    icp_data = [score_icp_record(row, config) for _, row in df.iterrows()]
    columns = [f"icp_{dimension}" for dimension in config] + ["icp_score", "icp_tier"]
    icp_df = pd.DataFrame(icp_data, columns=columns, index=df.index)
    return pd.concat([df, icp_df], axis=1)
