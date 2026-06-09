"""Job title standardization — normalize titles to canonical forms."""

from __future__ import annotations

import re

import pandas as pd


# C-level standardization
CLEVEL_MAP = {
    "ceo": "Chief Executive Officer",
    "cfo": "Chief Financial Officer",
    "cto": "Chief Technology Officer",
    "cmo": "Chief Marketing Officer",
    "coo": "Chief Operating Officer",
    "cio": "Chief Information Officer",
    "cpo": "Chief Product Officer",
    "cro": "Chief Revenue Officer",
    "cso": "Chief Security Officer",
    "chro": "Chief Human Resources Officer",
    "cdo": "Chief Data Officer",
    "cco": "Chief Communications Officer",
}

# VP standardization
VP_MAP = {
    "vp": "Vice President",
    "svp": "Senior Vice President",
    "evp": "Executive Vice President",
    "avp": "Assistant Vice President",
}

# Seniority prefixes
SENIORITY_MAP = {
    "sr": "Senior",
    "sr.": "Senior",
    "snr": "Senior",
    "jr": "Junior",
    "jr.": "Junior",
    "jnr": "Junior",
    "assoc": "Associate",
    "assoc.": "Associate",
    "asst": "Assistant",
    "asst.": "Assistant",
    "exec": "Executive",
    "exec.": "Executive",
    "mgr": "Manager",
    "dir": "Director",
}

# Department keywords for classification
DEPARTMENTS = {
    "sales": ["sales", "account executive", "ae", "sdr", "bdr", "business development", "revenue"],
    "marketing": ["marketing", "demand gen", "content", "brand", "growth", "digital marketing"],
    "engineering": ["engineer", "developer", "software", "devops", "sre", "frontend", "backend", "fullstack"],
    "product": ["product manager", "product owner", "product lead", "pm"],
    "design": ["design", "ux", "ui", "creative"],
    "finance": ["finance", "accounting", "controller", "treasurer", "bookkeeper"],
    "hr": ["human resources", "hr", "people ops", "talent", "recruiting", "recruiter"],
    "legal": ["legal", "counsel", "attorney", "compliance officer"],
    "operations": ["operations", "ops", "logistics", "supply chain"],
    "customer_success": ["customer success", "cs", "account manager", "client"],
    "support": ["support", "helpdesk", "technical support"],
    "data": ["data", "analytics", "bi", "data science", "machine learning"],
    "it": ["it", "information technology", "sysadmin", "network"],
    "executive": ["chief", "president", "founder", "co-founder", "ceo", "cfo", "cto"],
}

# Seniority levels
SENIORITY_LEVELS = {
    "c_level": ["chief", "ceo", "cfo", "cto", "cmo", "coo", "cio", "cpo", "cro"],
    "vp": ["vice president", "vp", "svp", "evp"],
    "director": ["director", "head of"],
    "manager": ["manager", "lead", "supervisor", "team lead"],
    "senior": ["senior", "sr", "principal", "staff"],
    "mid": ["specialist", "analyst", "associate"],
    "junior": ["junior", "jr", "entry", "intern", "trainee", "assistant"],
}


def standardize_title(title: str) -> dict:
    """Standardize a job title."""
    if not title or not title.strip():
        return {"standardized": "", "department": "unknown", "seniority": "unknown", "changes": []}

    original = title.strip()
    result = original
    changes = []

    # Remove extra whitespace
    result = re.sub(r'\s+', ' ', result).strip()

    # Expand C-level abbreviations
    words = result.split()
    new_words = []
    for word in words:
        lower = word.lower().rstrip('.')
        if lower in CLEVEL_MAP:
            new_words.append(CLEVEL_MAP[lower])
            changes.append(f"{word} -> {CLEVEL_MAP[lower]}")
        elif lower in VP_MAP:
            new_words.append(VP_MAP[lower])
            changes.append(f"{word} -> {VP_MAP[lower]}")
        elif lower in SENIORITY_MAP:
            new_words.append(SENIORITY_MAP[lower])
            changes.append(f"{word} -> {SENIORITY_MAP[lower]}")
        else:
            new_words.append(word)
    result = ' '.join(new_words)

    # Title case if all lowercase or all uppercase
    if result == result.lower() or result == result.upper():
        result = result.title()
        # Fix common prepositions
        for prep in ["Of", "And", "The", "For", "In", "At", "To"]:
            result = result.replace(f" {prep} ", f" {prep.lower()} ")
        changes.append("applied_title_case")

    # Classify department
    department = _classify_department(result)

    # Classify seniority
    seniority = _classify_seniority(result)

    return {
        "standardized": result,
        "department": department,
        "seniority": seniority,
        "changes": changes,
    }


def _classify_department(title: str) -> str:
    """Classify title into department."""
    lower = title.lower()
    for dept, keywords in DEPARTMENTS.items():
        for kw in keywords:
            if kw in lower:
                return dept
    return "other"


def _classify_seniority(title: str) -> str:
    """Classify title seniority level."""
    lower = title.lower()
    for level, keywords in SENIORITY_LEVELS.items():
        for kw in keywords:
            if kw in lower:
                return level
    return "mid"


def standardize_titles_in_df(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Standardize job titles in a DataFrame."""
    df = df.copy()

    title_col = None
    for col in df.columns:
        if any(x in col.lower() for x in ["title", "job_title", "jobtitle", "position", "role"]):
            title_col = col
            break

    if not title_col:
        return df, {"error": "No title column found"}

    results = df[title_col].apply(lambda x: standardize_title(str(x)) if pd.notna(x) else standardize_title(""))

    df[title_col] = results.apply(lambda x: x["standardized"])
    df["title_department"] = results.apply(lambda x: x["department"])
    df["title_seniority"] = results.apply(lambda x: x["seniority"])

    dept_counts = df["title_department"].value_counts().to_dict()
    seniority_counts = df["title_seniority"].value_counts().to_dict()

    report = {
        "records_processed": len(df),
        "titles_standardized": sum(1 for r in results if r["changes"]),
        "department_distribution": dept_counts,
        "seniority_distribution": seniority_counts,
    }

    return df, report
