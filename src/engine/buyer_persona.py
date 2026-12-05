"""Buyer persona classification: sort contacts into persona types by job title.

Rule based. Title and department keywords are matched as whole words, so "cto"
never matches "Director" and "it" never matches "Recruiting". When no
department or seniority is passed in, both are read from the title itself.
"""

from __future__ import annotations

import re

import pandas as pd

from engine.columns import seniority_key, text, title_column
from engine.title_standardization import CLEVEL_MAP, classify_title, has_keyword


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
        "seniority_max": "senior",
        "buying_role": "end_user",
        "messaging_focus": "ease_of_use",
    },
}

SENIORITY_ORDER = ["intern", "junior", "mid", "senior", "manager", "director", "vp", "c_level"]

# "chief executive officer" -> "ceo", longest names first so the right one wins
_LONG_TO_SHORT = sorted(((full.lower(), short) for short, full in CLEVEL_MAP.items()),
                        key=lambda pair: -len(pair[0]))
_FILLER_WORDS = {"of", "the", "and", "for"}


def _shorten_title(title: str) -> str:
    """Lower-case title with long forms shortened ("Chief Executive Officer" reads "ceo")."""
    lower = re.sub(r"\s+", " ", title.lower().replace(".", "")).strip()
    lower = lower.replace("vice president", "vp").replace("vice-president", "vp")
    for full, short in _LONG_TO_SHORT:
        lower = lower.replace(full, short)
    return lower


def _title_matches(short_title: str, words: set[str], phrase: str) -> bool:
    """True when the phrase, or every word of it, is in the title as whole words.

    "director marketing" matches "Director of Marketing" and "Marketing Director".
    """
    if has_keyword(short_title, [phrase]):
        return True
    needed = [w for w in phrase.split() if w not in _FILLER_WORDS]
    return len(needed) > 1 and all(w in words for w in needed)


def classify_persona(title: str, department: str = "", seniority: str = "") -> dict:
    """Classify a contact into a buyer persona.

    Scoring per persona: 0.6 for a title match, 0.25 for a department match
    and 0.15 when the seniority is at or above the persona's minimum. A blank
    title gives "unknown".
    """
    title = text(title)
    if not title:
        return {"persona": "unknown", "persona_name": "Unknown", "confidence": 0.0, "buying_role": "unknown", "messaging_focus": "general"}

    short_title = _shorten_title(title)
    words = set(re.findall(r"[a-z0-9]+", short_title))

    # Fill in what the caller did not give from the title itself
    read = classify_title(title)
    department = text(department) or (read.get("department") or "")
    seniority = seniority_key(seniority) or seniority_key(read.get("seniority")) or ""

    # Try each persona
    best_match = None
    best_score = 0.0

    for persona_id, persona in DEFAULT_PERSONAS.items():
        score = 0.0

        # A manager or above is never an individual contributor ("Executive Director")
        max_sen = persona.get("seniority_max")
        if max_sen and seniority in SENIORITY_ORDER and not _seniority_meets(max_sen, seniority):
            continue

        # Title match
        if any(_title_matches(short_title, words, ptitle) for ptitle in persona["titles"]):
            score += 0.6

        # Department match
        if department and has_keyword(department, persona["departments"]):
            score += 0.25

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


def _named_column(df: pd.DataFrame, names: list[str]) -> str | None:
    """The first column whose lower-case name is in ``names`` (in that order)."""
    by_name = {str(c).lower(): c for c in reversed(list(df.columns))}
    for name in names:
        if name in by_name:
            return by_name[name]
    return None


def classify_personas_in_df(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Classify buyer personas for all records.

    In the report "total_classified" counts the records that matched a
    named persona. Records with a blank title ("unknown") or a title that
    fits no persona ("other") are not counted.
    """
    df = df.copy()

    title_col = title_column(df)
    if not title_col:
        return df, {"error": "No title column found"}

    dept_col = _named_column(df, ["title_department", "department", "dept", "job_function"])
    sen_col = _named_column(df, ["title_seniority", "seniority", "seniority_level"])

    results = []
    for title, dept, sen in zip(
        df[title_col],
        df[dept_col] if dept_col else [""] * len(df),
        df[sen_col] if sen_col else [""] * len(df),
    ):
        results.append(classify_persona(text(title), text(dept), text(sen)))

    df["buyer_persona"] = [r["persona"] for r in results]
    df["persona_name"] = [r["persona_name"] for r in results]
    df["buying_role"] = [r["buying_role"] for r in results]
    df["messaging_focus"] = [r["messaging_focus"] for r in results]

    persona_dist = df["buyer_persona"].value_counts().to_dict()
    role_dist = df["buying_role"].value_counts().to_dict()

    return df, {
        "records_processed": len(df),
        "total_classified": sum(1 for r in results if r["persona"] not in ("unknown", "other")),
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
