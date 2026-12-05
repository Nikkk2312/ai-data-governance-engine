"""Job title standardization: one canonical spelling, plus seniority and department.

"VP Sales", "vp sales", "V.P. Sales", "Vice President, Sales" and
"Vice President of Sales" all become "Vice President of Sales".

Everything here is rule based and deterministic. Keywords are matched as whole
words, so "cto" never matches "Director" and "it" never matches "Recruiting".
The original title is never overwritten: the result goes to a new column.
"""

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
    "ciso": "Chief Information Security Officer",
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

# Other abbreviations, expanded word by word
SENIORITY_MAP = {
    "sr": "Senior",
    "snr": "Senior",
    "jr": "Junior",
    "jnr": "Junior",
    "assoc": "Associate",
    "asst": "Assistant",
    "exec": "Executive",
    "mgr": "Manager",
    "mngr": "Manager",
    "dir": "Director",
    "coord": "Coordinator",
    "admin": "Administrator",
    "dev": "Developer",
    "ops": "Operations",
    "mktg": "Marketing",
    "mkt": "Marketing",
    "acct": "Account",
    "rep": "Representative",
    "svc": "Service",
    "mgmt": "Management",
    "dept": "Department",
    "intl": "International",
    "natl": "National",
    "biz": "Business",
    "eng": "Engineer",  # becomes "Engineering" after a leadership rank, see below
    "engr": "Engineer",
}

# Short forms that stay upper case
ACRONYMS = {
    "hr", "it", "qa", "ui", "ux", "seo", "sem", "crm", "erp", "pr", "bi", "ai", "ml", "sre",
    "sdr", "bdr", "ae", "csm", "pmo", "b2b", "b2c", "saas", "api", "gtm", "abm", "kyc", "aml",
    "pm", "pmm", "cx", "smb", "roi", "ppc", "cad", "erp", "hris",
    "us", "uk", "eu", "emea", "apac", "latam", "na", "ii", "iii", "iv",
}

SMALL_WORDS = {"of", "and", "the", "for", "in", "at", "to", "on", "a", "an", "de", "la", "du", "von", "van"}

# Leadership ranks that take "of <function>"
_OF_RANKS = (
    "Senior Vice President", "Executive Vice President", "Assistant Vice President",
    "Vice President", "Senior Director", "Director",
)
# Functions we are confident enough about to reorder ("Sales Director" -> "Director of Sales")
_KNOWN_FUNCTIONS = {
    "sales", "marketing", "engineering", "finance", "operations", "product", "growth",
    "revenue", "revenue operations", "sales operations", "marketing operations", "customer success",
    "human resources", "hr", "it", "information technology", "legal", "design", "data", "analytics",
    "security", "strategy", "partnerships", "business development", "communications", "support",
    "customer support", "procurement", "people", "talent", "demand generation", "content",
}

# Department keywords for classification. Order matters: the first hit wins.
DEPARTMENTS = {
    "customer_success": ["customer success", "client success", "csm", "account manager", "account management",
                         "customer experience", "client services", "client relations"],
    "sales": ["sales", "account executive", "ae", "sdr", "bdr", "business development", "sales development",
              "inside sales",
              "revenue", "partnerships", "channel"],
    "marketing": ["marketing", "demand generation", "demand gen", "content", "brand", "growth",
                  "communications", "seo", "sem", "pr", "public relations", "social media", "events"],
    "engineering": ["engineer", "engineering", "developer", "software development", "web development",
                    "development manager", "development lead", "software", "devops", "sre",
                    "frontend", "backend", "fullstack", "full stack", "architect", "technology", "technical",
                    "programmer", "qa"],
    "product": ["product", "product manager", "product owner", "product lead"],
    "design": ["design", "designer", "ux", "ui", "creative", "art"],
    "data": ["data", "analytics", "analyst", "bi", "business intelligence", "data science",
             "machine learning", "insights", "research"],
    "finance": ["finance", "financial", "accounting", "accountant", "controller", "treasurer",
                "treasury", "bookkeeper", "payroll", "audit", "auditor", "tax"],
    "hr": ["human resources", "hr", "people", "people ops", "talent", "recruiting", "recruiter",
           "recruitment", "learning and development"],
    "legal": ["legal", "counsel", "attorney", "lawyer", "compliance", "paralegal"],
    "operations": ["operations", "revops", "revenue operations", "sales operations", "marketing operations",
                   "business operations", "logistics", "supply chain", "procurement", "facilities",
                   "project manager", "program manager", "office manager"],
    "support": ["support", "helpdesk", "help desk", "service desk", "customer service"],
    "it": ["it", "information technology", "sysadmin", "systems administrator", "network", "infrastructure",
           "security", "information security"],
    "executive": ["chief", "president", "founder", "co-founder", "cofounder", "owner", "partner",
                  "managing director", "general manager", "chairman", "chair", "board"],
}

# Seniority levels, highest first. The first hit wins.
SENIORITY_LEVELS = {
    "c_level": ["chief", "founder", "co-founder", "cofounder", "owner", "president", "managing director",
                "managing partner", "chairman", "chairwoman", "general partner"],
    "vp": ["vice president", "vp", "svp", "evp", "avp"],
    "director": ["director", "head of", "head", "chief of staff", "general manager"],
    "manager": ["manager", "supervisor", "team lead", "team leader"],
    "senior": ["senior", "sr", "principal", "staff", "lead"],
    "junior": ["junior", "jr", "entry", "entry level", "intern", "trainee", "apprentice", "assistant",
               "coordinator", "associate"],
    "mid": ["specialist", "analyst", "consultant", "representative", "executive", "engineer", "developer",
            "designer", "administrator", "officer", "advisor", "strategist", "architect", "scientist"],
}


def _keyword_pattern(keywords: list[str]) -> re.Pattern:
    ordered = sorted(keywords, key=len, reverse=True)
    return re.compile(r"(?<![a-z0-9])(?:" + "|".join(re.escape(k) for k in ordered) + r")(?![a-z0-9])")


_DEPARTMENT_PATTERNS = {dept: _keyword_pattern(kws) for dept, kws in DEPARTMENTS.items()}
_SENIORITY_PATTERNS = {level: _keyword_pattern(kws) for level, kws in SENIORITY_LEVELS.items()}
_CLEVEL_WORDS = re.compile(r"(?<![a-z0-9])(?:" + "|".join(CLEVEL_MAP) + r")(?![a-z0-9])")
_ASSISTANT_TO = re.compile(r"\b(assistant|secretary|aide|advisor|adviser)\s+to\b|\bexecutive assistant\b|\boffice of\b")


def has_keyword(text: str, keywords: list[str]) -> bool:
    """True when any keyword appears in ``text`` as a whole word or phrase (case-insensitive)."""
    if not text or not keywords:
        return False
    return bool(_keyword_pattern([k.lower() for k in keywords]).search(text.lower()))


def _is_blank(title) -> bool:
    if title is None:
        return True
    try:
        if pd.isna(title):
            return True
    except (TypeError, ValueError):
        pass
    return not str(title).strip() or str(title).strip().lower() in ("nan", "none", "null", "n/a", "na", "-")


def _case_word(word: str, position: int) -> str:
    """Title-case one word, keeping acronyms upper and small words lower."""
    core = word.strip("()[],.;:")
    lower = core.lower()
    if not core:
        return word
    if lower in ACRONYMS:
        fixed = core.upper()
    elif lower in SMALL_WORDS and position > 0:
        fixed = lower
    elif "-" in core:
        fixed = "-".join(p[:1].upper() + p[1:].lower() if p else p for p in core.split("-"))
    else:
        fixed = core[:1].upper() + core[1:].lower()
    return word.replace(core, fixed, 1)


def standardize_title(title: str) -> dict:
    """Standardize a job title.

    Returns {"standardized", "department", "seniority", "changes"}. A blank
    title gives an empty string and "unknown" for both classifications.
    """
    if _is_blank(title):
        return {"standardized": "", "department": "unknown", "seniority": "unknown", "changes": []}

    original = re.sub(r"\s+", " ", str(title)).strip()
    changes: list[str] = []

    # "V.P." -> "VP", "C.E.O." -> "CEO"
    result = re.sub(r"\b([A-Za-z])\.([A-Za-z])\.(?:([A-Za-z])\.)?(?:([A-Za-z])\.)?",
                    lambda m: "".join(g for g in m.groups() if g), original)
    # "Co Founder", "Cofounder" -> "Co-Founder"
    result = re.sub(r"\bco[\s-]?founder\b", "Co-Founder", result, flags=re.IGNORECASE)
    # Give separators room so words can be handled one by one
    result = re.sub(r"\s*([,/&])\s*", r" \1 ", result)
    result = re.sub(r"\s+", " ", result).strip()

    # A seniority note in brackets moves to the front: "Marketing Manager (Sr)" -> "Sr Marketing Manager"
    bracket = re.search(r"\(\s*(sr|snr|senior|jr|jnr|junior|lead|principal)\.?\s*\)", result, flags=re.IGNORECASE)
    if bracket:
        result = (bracket.group(1) + " " + (result[:bracket.start()] + result[bracket.end():])).strip()
        result = re.sub(r"\s+", " ", result)

    words = result.split(" ")
    expanded: list[str] = []
    for word in words:
        bare = word.strip("()[]").rstrip(".").lower()
        replacement = CLEVEL_MAP.get(bare) or VP_MAP.get(bare) or SENIORITY_MAP.get(bare)
        if replacement and bare not in ("dev",):
            expanded.append(replacement)
            changes.append(f"{word} -> {replacement}")
        elif bare == "dev":
            expanded.append("Developer" if word is words[-1] else "Development")
            changes.append(f"{word} -> {expanded[-1]}")
        else:
            expanded.append(word)
    result = " ".join(expanded)

    # Casing: fix titles typed in all caps or all lower case, and acronyms everywhere
    letters = [c for c in original if c.isalpha()]
    shouting = bool(letters) and (original == original.upper() or original == original.lower())
    cased = []
    for position, word in enumerate(result.split(" ")):
        core = word.strip("()[],.;:")
        if core.lower() in ACRONYMS:
            cased.append(word.replace(core, core.upper(), 1))
        elif core.lower() in SMALL_WORDS and position > 0:
            cased.append(word.replace(core, core.lower(), 1))
        elif shouting or core.islower() or (core.isupper() and len(core) > 5):
            cased.append(_case_word(word, position))
        else:
            cased.append(word)
    if cased != result.split(" "):
        changes.append("fixed_casing")
    result = " ".join(cased)

    # "Eng Director" was expanded to "Engineer Director": before a rank it means the department
    result = re.sub(r"\bEngineer (Director|Manager|Lead|Vice President)\b", r"Engineering \1", result)

    # Rank patterns: "Vice President, Sales" / "Vice President Sales" -> "Vice President of Sales"
    for rank in _OF_RANKS:
        match = re.match(rf"^{rank}\s*(?:,|-|:)?\s+(?!of\b|and\b|&)(.+)$", result, flags=re.IGNORECASE)
        if match and match.group(1).strip().lower().lstrip(", ") not in ("general", "emeritus", "elect"):
            rest = match.group(1).strip().lstrip(",-: ").strip()
            if rest:
                result = f"{rank} of {rest}"
                changes.append("added_of")
            break
    # "Head, Growth" -> "Head of Growth"
    match = re.match(r"^Head\s*,\s*(.+)$", result, flags=re.IGNORECASE)
    if match:
        result = f"Head of {match.group(1).strip()}"
        changes.append("added_of")
    # "Sales Director" -> "Director of Sales" (only for functions we know)
    match = re.match(r"^(.+?)\s+Director$", result, flags=re.IGNORECASE)
    if match and match.group(1).strip().lower() in _KNOWN_FUNCTIONS:
        result = f"Director of {match.group(1).strip()}"
        changes.append("reordered")
    # "Manager, Revenue Operations" / "Manager Operations" -> "Revenue Operations Manager"
    match = re.match(r"^((?:Senior |Junior |Assistant |Associate )?)Manager\s*,?\s+(?!of\b)(.+)$", result,
                     flags=re.IGNORECASE)
    if match and match.group(2).strip().lower() in _KNOWN_FUNCTIONS:
        result = f"{match.group(1)}{match.group(2).strip()} Manager"
        changes.append("reordered")
    # "Analyst, Data" -> "Data Analyst"
    match = re.match(r"^(Analyst|Engineer|Specialist|Coordinator|Consultant)\s*,\s*(.+)$", result, flags=re.IGNORECASE)
    if match and match.group(2).strip().lower() in _KNOWN_FUNCTIONS:
        result = f"{match.group(2).strip()} {match.group(1)}"
        changes.append("reordered")

    # "Engineer" right after a leadership rank is the department: "Director of Engineer" -> "... Engineering"
    result = re.sub(r"\b((?:Vice President|Director|Head|Chief|Manager) (?:of )?)Engineer$", r"\1Engineering", result)
    result = re.sub(r"\s+,", ",", result)
    result = re.sub(r"\s+", " ", result).strip(" ,")

    if result != original and not changes:
        changes.append("cleaned_spacing")

    return {
        "standardized": result,
        "department": _classify_department(result),
        "seniority": _classify_seniority(result),
        "changes": changes,
    }


def _classify_department(title: str) -> str:
    """Classify title into department. Whole-word matches only; the longest keyword wins."""
    lower = title.lower()
    assistant = bool(_ASSISTANT_TO.search(lower))
    # A C-level or founder title belongs to the executive team, whatever follows
    if not assistant and "chief of staff" not in lower and not re.search(r"\bvice president\b", lower):
        if _SENIORITY_PATTERNS["c_level"].search(lower) or _CLEVEL_WORDS.search(lower):
            return "executive"
    best, best_len = "other", 0
    for dept, pattern in _DEPARTMENT_PATTERNS.items():
        if dept == "executive":
            continue
        for match in pattern.finditer(lower):
            if len(match.group(0)) > best_len:
                best, best_len = dept, len(match.group(0))
    if best == "other" and not assistant and _DEPARTMENT_PATTERNS["executive"].search(lower):
        return "executive"
    return best


def seniority_match(title: str) -> str | None:
    """Seniority level named by the title, or None when no keyword says. Highest rank first."""
    lower = str(title or "").lower()
    if not lower.strip():
        return None
    if _ASSISTANT_TO.search(lower):
        return "junior"
    if "chief of staff" in lower:
        return "director"
    if _CLEVEL_WORDS.search(lower):
        return "c_level"
    without_vp = re.sub(r"\bvice president\b", "vp", lower)
    for level, pattern in _SENIORITY_PATTERNS.items():
        if pattern.search(without_vp):
            return level
    return None


def department_match(title: str) -> str | None:
    """Department named by the title, or None when no keyword says."""
    if not str(title or "").strip():
        return None
    department = _classify_department(str(title))
    return None if department == "other" else department


def _classify_seniority(title: str) -> str:
    """Classify title seniority level. A title with no rank keyword counts as mid level."""
    return seniority_match(title) or "mid"


def classify_title(title) -> dict:
    """Seniority and department for one title, without rewriting it."""
    if _is_blank(title):
        return {"seniority": None, "department": None}
    standardized = standardize_title(str(title))
    return {"seniority": standardized["seniority"], "department": standardized["department"]}


def find_title_column(df: pd.DataFrame) -> str | None:
    """Find the column that holds the raw job title."""
    from engine.columns import title_column
    return title_column(df)


def standardize_titles_in_df(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Standardize job titles in a DataFrame.

    Adds ``<title column>_standardized``, ``title_department`` and
    ``title_seniority``. The original column is left as it was, and rows with
    no title stay empty. Safe to run more than once.
    """
    df = df.copy()

    title_col = find_title_column(df)
    if not title_col:
        return df, {"error": "No title column found", "records_processed": len(df), "titles_standardized": 0}

    results = df[title_col].map(standardize_title)
    has_title = ~df[title_col].map(_is_blank)

    df[f"{title_col}_standardized"] = results.map(lambda r: r["standardized"]).where(has_title, None)
    df["title_department"] = results.map(lambda r: r["department"]).where(has_title, None)
    df["title_seniority"] = results.map(lambda r: r["seniority"]).where(has_title, None)

    changed = int(sum(1 for keep, r in zip(has_title, results) if keep and r["changes"]))
    report = {
        "records_processed": len(df),
        "titles_found": int(has_title.sum()),
        "titles_standardized": changed,
        "distinct_titles_before": int(df.loc[has_title, title_col].nunique()),
        "distinct_titles_after": int(df.loc[has_title, f"{title_col}_standardized"].nunique()),
        "department_distribution": df.loc[has_title, "title_department"].value_counts().to_dict(),
        "seniority_distribution": df.loc[has_title, "title_seniority"].value_counts().to_dict(),
    }

    return df, report
