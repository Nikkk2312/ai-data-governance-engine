"""Buyer persona classification — categorize contacts into persona types."""

from __future__ import annotations

import pandas as pd


# Default persona definitions
DEFAULT_PERSONAS = {
    "technical_decision_maker": {
        "name": "Technical Decision Maker",
        "titles": ["cto", "vp engineering", "director engineering", "head of engineering",
                   "chief architect", "vp technology", "svp engineering"],
        "departments": ["engineering", "technology", "it"],
        "seniority_min": "director",
        "buying_role": "decision_maker",
        "messaging_focus": "technical_capabilities",
    },
    "business_decision_maker": {
        "name": "Business Decision Maker",
        "titles": ["ceo", "coo", "president", "gm", "general manager", "managing director",
                   "vp operations", "chief revenue officer"],
        "departments": ["executive", "operations", "general_management"],
        "seniority_min": "vp",
        "buying_role": "decision_maker",
        "messaging_focus": "roi_business_impact",
    },
    "marketing_leader": {
        "name": "Marketing Leader",
        "titles": ["cmo", "vp marketing", "director marketing", "head of marketing",
                   "vp demand gen", "director growth", "head of growth"],
        "departments": ["marketing"],
        "seniority_min": "director",
        "buying_role": "influencer",
        "messaging_focus": "pipeline_lead_quality",
    },
    "sales_leader": {
        "name": "Sales Leader",
        "titles": ["cro", "vp sales", "director sales", "head of sales",
                   "svp sales", "chief revenue officer"],
        "departments": ["sales"],
        "seniority_min": "director",
        "buying_role": "influencer",
        "messaging_focus": "revenue_efficiency",
    },
    "operations_leader": {
        "name": "Operations/RevOps Leader",
        "titles": ["vp operations", "director ops", "head of revops",
                   "revenue operations", "sales operations", "marketing operations",
                   "director revops", "head of operations"],
        "departments": ["operations", "revops"],
        "seniority_min": "manager",
        "buying_role": "champion",
        "messaging_focus": "efficiency_automation",
    },
    "data_leader": {
        "name": "Data/Analytics Leader",
        "titles": ["cdo", "chief data officer", "vp data", "director analytics",
                   "head of data", "director data", "vp analytics"],
        "departments": ["data", "analytics"],
        "seniority_min": "director",
        "buying_role": "champion",
        "messaging_focus": "data_quality_governance",
    },
    "individual_contributor": {
        "name": "Individual Contributor",
        "titles": ["analyst", "specialist", "coordinator", "associate",
                   "representative", "executive"],
        "departments": [],
        "seniority_min": "junior",
        "buying_role": "end_user",
        "messaging_focus": "ease_of_use",
    },
}

SENIORITY_ORDER = ["intern", "junior", "mid", "senior", "manager", "director", "vp", "c_level"]


def classify_persona(title: str, department: str = "", seniority: str = "") -> dict:
    """Classify a contact into a buyer persona."""
    if not title:
        return {"persona": "unknown", "persona_name": "Unknown", "confidence": 0.0, "buying_role": "unknown", "messaging_focus": "general"}

    lower_title = title.lower()

    # Try each persona
    best_match = None
    best_score = 0.0

    for persona_id, persona in DEFAULT_PERSONAS.items():
        score = 0.0

        # Title match
        for ptitle in persona["titles"]:
            if ptitle in lower_title:
                score += 0.6
                break

        # Department match
        if department:
            for pdept in persona["departments"]:
                if pdept in department.lower():
                    score += 0.25
                    break

        # Seniority match
        if seniority:
            min_sen = persona["seniority_min"]
            if _seniority_meets(seniority, min_sen):
                score += 0.15

        if score > best_score:
            best_score = score
            best_match = persona_id

    if best_match and best_score >= 0.4:
        persona = DEFAULT_PERSONAS[best_match]
        return {
            "persona": best_match,
            "persona_name": persona["name"],
            "buying_role": persona["buying_role"],
            "messaging_focus": persona["messaging_focus"],
            "confidence": round(min(best_score, 1.0), 2),
        }

    return {
        "persona": "other",
        "persona_name": "Other",
        "buying_role": "unknown",
        "messaging_focus": "general",
        "confidence": 0.2,
    }


def classify_personas_in_df(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Classify buyer personas for all records."""
    df = df.copy()

    title_col = None
    for col in df.columns:
        if any(x in col.lower() for x in ["title", "job_title", "jobtitle", "position"]):
            title_col = col
            break

    if not title_col:
        return df, {"error": "No title column found"}

    dept_col = None
    for col in df.columns:
        if "department" in col.lower() or "title_department" in col.lower():
            dept_col = col
            break

    sen_col = None
    for col in df.columns:
        if "seniority" in col.lower() or "title_seniority" in col.lower():
            sen_col = col
            break

    results = []
    for _, row in df.iterrows():
        title = str(row.get(title_col, "")) if pd.notna(row.get(title_col)) else ""
        dept = str(row.get(dept_col, "")) if dept_col and pd.notna(row.get(dept_col)) else ""
        sen = str(row.get(sen_col, "")) if sen_col and pd.notna(row.get(sen_col)) else ""
        results.append(classify_persona(title, dept, sen))

    df["buyer_persona"] = [r["persona"] for r in results]
    df["persona_name"] = [r["persona_name"] for r in results]
    df["buying_role"] = [r["buying_role"] for r in results]
    df["messaging_focus"] = [r["messaging_focus"] for r in results]

    persona_dist = df["buyer_persona"].value_counts().to_dict()
    role_dist = df["buying_role"].value_counts().to_dict()

    return df, {
        "records_processed": len(df),
        "persona_distribution": persona_dist,
        "buying_role_distribution": role_dist,
        "decision_makers": role_dist.get("decision_maker", 0),
        "champions": role_dist.get("champion", 0),
    }


def _seniority_meets(actual: str, minimum: str) -> bool:
    """Check if actual seniority meets minimum."""
    actual_idx = SENIORITY_ORDER.index(actual) if actual in SENIORITY_ORDER else 3
    min_idx = SENIORITY_ORDER.index(minimum) if minimum in SENIORITY_ORDER else 3
    return actual_idx >= min_idx


def get_persona_definitions() -> dict:
    return DEFAULT_PERSONAS
