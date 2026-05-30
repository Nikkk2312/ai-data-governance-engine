"""AI-Readiness scoring engine — the 4-C rubric (Complete, Consistent, Connected, Current)."""

from __future__ import annotations

import re
from datetime import datetime, timedelta

import pandas as pd


def score_completeness(row: pd.Series, required_fields: list[str], bonus_fields: list[str]) -> float:
    """Score based on how many required/bonus fields are filled."""
    if not required_fields:
        return 1.0

    required_filled = sum(1 for f in required_fields if f in row.index and pd.notna(row[f]) and str(row[f]).strip())
    required_score = required_filled / len(required_fields)

    bonus_score = 0.0
    if bonus_fields:
        bonus_filled = sum(1 for f in bonus_fields if f in row.index and pd.notna(row[f]) and str(row[f]).strip())
        bonus_score = bonus_filled / len(bonus_fields) * 0.2  # Bonus contributes up to 20% extra

    return min(1.0, required_score + bonus_score)


def score_consistency(row: pd.Series, checks: list[str]) -> float:
    """Score format consistency (valid email format, proper casing, etc.)."""
    if not checks:
        return 1.0

    passed = 0
    evaluated = 0

    for check in checks:
        if check == "email_format":
            email_cols = [c for c in row.index if "email" in c.lower() and "normalized" not in c.lower()]
            for col in email_cols:
                val = row.get(col)
                if pd.notna(val) and isinstance(val, str):
                    evaluated += 1
                    if re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", val.strip()):
                        passed += 1

        elif check == "domain_format":
            domain_cols = [c for c in row.index if "domain" in c.lower() or "website" in c.lower()]
            for col in domain_cols:
                val = row.get(col)
                if pd.notna(val) and isinstance(val, str):
                    evaluated += 1
                    if not val.startswith("http") and "." in val:
                        passed += 1

        elif check == "name_casing":
            name_cols = [c for c in row.index if any(k in c.lower() for k in ["first_name", "last_name"])]
            for col in name_cols:
                val = row.get(col)
                if pd.notna(val) and isinstance(val, str):
                    evaluated += 1
                    if not val.isupper() and not val.islower() and val[0].isupper():
                        passed += 1

        elif check == "phone_format":
            phone_cols = [c for c in row.index if "phone" in c.lower()]
            for col in phone_cols:
                val = row.get(col)
                if pd.notna(val):
                    evaluated += 1
                    phone_str = str(val).strip()
                    if re.match(r"^[\+\d\s\-\(\)]{7,}$", phone_str):
                        passed += 1

    return passed / evaluated if evaluated > 0 else 1.0


def score_connectedness(row: pd.Series, checks: list[str]) -> float:
    """Score how well the record links to other entities."""
    if not checks:
        return 1.0

    passed = 0
    evaluated = 0

    for check in checks:
        if check == "has_company_match":
            evaluated += 1
            company_cols = [c for c in row.index if "company" in c.lower()]
            if any(pd.notna(row.get(c)) and str(row.get(c)).strip() for c in company_cols):
                passed += 1

        elif check == "email_domain_matches_company":
            evaluated += 1
            email_norm = None
            domain_canon = None
            for c in row.index:
                if "email" in c.lower() and "normalized" in c.lower():
                    email_norm = row.get(c)
                if "domain" in c.lower() and "canonical" in c.lower():
                    domain_canon = row.get(c)

            if email_norm and domain_canon and "@" in str(email_norm):
                email_domain = str(email_norm).split("@")[1]
                if email_domain == str(domain_canon):
                    passed += 1

        elif check == "has_enrichment_source":
            evaluated += 1
            # Check if any enrichment-related field exists and is filled
            enrichment_cols = [c for c in row.index if any(k in c.lower() for k in ["source", "enriched", "verified"])]
            if enrichment_cols and any(pd.notna(row.get(c)) for c in enrichment_cols):
                passed += 1
            elif not enrichment_cols:
                # No enrichment columns exist yet — neutral (don't penalize pre-enrichment)
                passed += 0.5

    return min(1.0, passed / evaluated) if evaluated > 0 else 0.5


def score_currentness(row: pd.Series, stale_threshold_days: int, date_fields: list[str]) -> float:
    """Score based on record freshness."""
    now = datetime.now()
    threshold = timedelta(days=stale_threshold_days)

    for field in date_fields:
        if field in row.index and pd.notna(row[field]):
            try:
                date_val = pd.to_datetime(row[field])
                age = now - date_val
                if age > threshold:
                    return max(0.0, 1.0 - (age.days / (stale_threshold_days * 3)))
                return 1.0
            except (ValueError, TypeError):
                continue

    # No date field available — neutral score
    return 0.6


def score_record(row: pd.Series, rubric_config: dict) -> dict:
    """Compute the full 4-C score for a single record."""
    completeness_cfg = rubric_config.get("completeness", {})
    consistency_cfg = rubric_config.get("consistency", {})
    connected_cfg = rubric_config.get("connectedness", {})
    current_cfg = rubric_config.get("currentness", {})

    scores = {
        "completeness": score_completeness(
            row,
            completeness_cfg.get("required_fields", []),
            completeness_cfg.get("bonus_fields", []),
        ),
        "consistency": score_consistency(row, consistency_cfg.get("checks", [])),
        "connectedness": score_connectedness(row, connected_cfg.get("checks", [])),
        "currentness": score_currentness(
            row,
            current_cfg.get("stale_threshold_days", 90),
            current_cfg.get("date_fields", []),
        ),
    }

    # Weighted composite
    weights = {
        "completeness": completeness_cfg.get("weight", 0.30),
        "consistency": consistency_cfg.get("weight", 0.25),
        "connectedness": connected_cfg.get("weight", 0.25),
        "currentness": current_cfg.get("weight", 0.20),
    }

    composite = sum(scores[k] * weights[k] for k in scores)
    scores["composite"] = round(composite, 4)

    return scores


def assign_tier(composite_score: float, tiers_config: dict) -> str:
    """Assign AI-readiness tier based on composite score."""
    if composite_score >= tiers_config.get("ai_ready", {}).get("min_score", 0.80):
        return tiers_config.get("ai_ready", {}).get("label", "AI-Ready")
    elif composite_score >= tiers_config.get("needs_work", {}).get("min_score", 0.50):
        return tiers_config.get("needs_work", {}).get("label", "Needs Work")
    else:
        return tiers_config.get("not_ready", {}).get("label", "Not AI-Ready")


def score_dataset(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Score every record in the dataset and append score columns."""
    scoring_cfg = config.get("scoring", {})
    rubric = scoring_cfg.get("rubric", {})
    tiers = scoring_cfg.get("tiers", {})

    scores_data = []
    for _, row in df.iterrows():
        record_scores = score_record(row, rubric)
        record_scores["tier"] = assign_tier(record_scores["composite"], tiers)
        scores_data.append(record_scores)

    scores_df = pd.DataFrame(scores_data)
    return pd.concat([df.reset_index(drop=True), scores_df], axis=1)
