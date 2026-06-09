"""ICP (Ideal Customer Profile) fit scoring engine — configurable, multi-dimensional."""

from __future__ import annotations

import pandas as pd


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


def _score_range(value, ideal_range: list) -> float:
    """Score a numeric value based on an ideal range."""
    if value is None or not isinstance(value, (int, float)):
        return 0.3  # Unknown = neutral-low
    low, high = ideal_range
    if low <= value <= high:
        return 1.0
    elif value < low:
        return max(0.1, 1.0 - (low - value) / low)
    else:
        return max(0.1, 1.0 - (value - high) / high)


def _score_categorical(value: str | None, ideal: list[str], partial: list[str] = None) -> float:
    """Score a categorical value against ideal and partial matches."""
    if not value or not isinstance(value, str):
        return 0.2
    value_lower = value.strip().lower()
    if any(v.lower() == value_lower for v in ideal):
        return 1.0
    if partial and any(v.lower() == value_lower for v in partial):
        return 0.6
    return 0.2


def score_icp_record(row: pd.Series, icp_config: dict = None) -> dict:
    """Score a single record against ICP criteria."""
    config = icp_config or DEFAULT_ICP
    scores = {}
    total_weight = 0
    weighted_sum = 0

    for dimension, cfg in config.items():
        weight = cfg.get("weight", 0.1)
        scoring_type = cfg.get("scoring", "boolean")
        score = 0.0

        if scoring_type == "range":
            # Look for employee_count or similar numeric field
            for col in row.index:
                if any(k in col.lower() for k in ["employee", "headcount", "company_size", "size"]):
                    try:
                        val = float(row[col]) if pd.notna(row[col]) else None
                    except (ValueError, TypeError):
                        val = None
                    score = _score_range(val, cfg.get("ideal_range", [10, 10000]))
                    break
            else:
                score = 0.3  # No data

        elif scoring_type == "categorical":
            field_value = None
            search_keys = {
                "seniority": ["seniority", "level", "management_level"],
                "department": ["department", "function", "business_function"],
                "industry": ["industry", "sector"],
            }
            keys = search_keys.get(dimension, [dimension])
            for col in row.index:
                if any(k in col.lower() for k in keys):
                    field_value = row[col] if pd.notna(row[col]) else None
                    break
            score = _score_categorical(
                str(field_value) if field_value else None,
                cfg.get("ideal_values", []),
                cfg.get("partial_values", []),
            )

        elif scoring_type == "deliverability":
            for col in row.index:
                if "deliverability" in col.lower():
                    try:
                        score = float(row[col]) if pd.notna(row[col]) else 0.3
                    except (ValueError, TypeError):
                        score = 0.3
                    break
            else:
                # Check email_category
                for col in row.index:
                    if "email_category" in col.lower():
                        cat = str(row[col]).lower() if pd.notna(row[col]) else ""
                        score = {"valid": 1.0, "catch-all": 0.6, "unknown": 0.4, "role-based": 0.3, "invalid": 0.1, "disposable": 0.05}.get(cat, 0.3)
                        break

        elif scoring_type == "completeness":
            filled = sum(1 for c in row.index if pd.notna(row[c]) and str(row[c]).strip())
            min_fields = cfg.get("min_fields", 7)
            score = min(1.0, filled / min_fields)

        elif scoring_type == "boolean":
            # Check if domain exists and is live
            found = False
            for col in row.index:
                if "domain" in col.lower() and "canonical" in col.lower():
                    if pd.notna(row[col]) and str(row[col]).strip():
                        score = 1.0
                        found = True
                        break
            if not found:
                score = 0.2

        scores[f"icp_{dimension}"] = round(score, 3)
        weighted_sum += score * weight
        total_weight += weight

    composite = weighted_sum / total_weight if total_weight > 0 else 0
    scores["icp_score"] = round(composite, 4)

    # Assign tier
    for tier_name, tier_cfg in sorted(ICP_TIERS.items()):
        if composite >= tier_cfg["min_score"]:
            scores["icp_tier"] = tier_name
    # The loop assigns the last matching tier, but we want the best (highest threshold)
    # Re-do with proper order
    scores["icp_tier"] = "Tier D"
    for tier_name in ["Tier A", "Tier B", "Tier C", "Tier D"]:
        if composite >= ICP_TIERS[tier_name]["min_score"]:
            scores["icp_tier"] = tier_name
            break

    return scores


def score_icp_dataframe(df: pd.DataFrame, icp_config: dict = None) -> pd.DataFrame:
    """Score all records in a DataFrame against ICP criteria."""
    df = df.copy()
    config = icp_config or DEFAULT_ICP

    icp_data = []
    for _, row in df.iterrows():
        scores = score_icp_record(row, config)
        icp_data.append(scores)

    icp_df = pd.DataFrame(icp_data)
    return pd.concat([df.reset_index(drop=True), icp_df], axis=1)
