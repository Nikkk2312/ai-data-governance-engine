"""Find the right column for a job, and read cell values safely.

Column names in real lists vary ("Email", "work_email", "E-mail Address"), and
the engine adds its own columns as it runs ("email_normalized",
"email_category"). The helpers here tell the two apart so a stage never treats
one of its own outputs as raw input when it is run a second time.
"""

from __future__ import annotations

import re

import pandas as pd

# Suffixes of columns this engine adds next to a source column.
DERIVED_SUFFIXES = (
    "_normalized", "_canonical", "_clean", "_standardized", "_e164", "_type", "_valid",
    "_national", "_category", "_status", "_seniority", "_department", "_confidence",
    "_source", "_inferred",
)

# Prefixes of columns this engine adds (the ICP stage writes icp_score, icp_tier and one
# column per dimension, such as icp_domain_presence).
DERIVED_PREFIXES = ("icp_",)

# Whole column names this engine adds.
ENGINE_COLUMNS = {
    "email_category", "deliverability_score", "is_role_based", "is_disposable", "has_mx",
    "completeness", "consistency", "connectedness", "currentness", "composite", "tier",
    "merged_records", "alt_emails", "seniority", "job_function", "title_confidence",
    "title_department", "title_seniority", "account_id", "account_match_method",
    "account_match_score", "icp_score", "icp_tier", "gdpr_flag", "ccpa_flag",
    "is_stale", "decay_risk", "days_since_update", "country_source", "country_inferred",
    "email_check_note", "enrichment_note", "domain_live", "http_status", "website_title",
    "website_description", "tech_stack", "wikidata_id", "founded_year", "score_reasons",
    "gdpr_reason",
    # Written by toolkit modules (industry codes, gender guess, workflow actions, phone details)
    "naics_code", "sic_code", "gender_detected", "workflow_tags", "workflow_alert", "phone_carrier",
}

_EMAIL_NAMES = {
    "email", "e-mail", "e_mail", "mail", "email_address", "emailaddress", "email address",
    "work_email", "business_email", "personal_email", "contact_email", "primary_email",
    "secondary_email", "email1", "email2", "email_1", "email_2",
}
_EMAIL_SKIP = (
    "status", "valid", "category", "score", "opt", "consent", "bounce", "count", "domain",
    "verified", "type", "source", "sent", "open", "click", "alt_", "is_", "has_", "date",
    "provider", "pattern", "security", "risk", "quality", "format", "template", "subject",
    "note", "check", "reason",
)
_PHONE_SKIP = (
    "type", "valid", "country", "carrier", "region", "dnc", "consent", "opt", "verified",
    "is_", "has_", "score", "status", "format",
)
_PERSON_NAME_COLUMNS = {
    "first_name", "last_name", "firstname", "lastname", "first", "last", "full_name",
    "fullname", "name", "contact_name", "surname", "middle_name", "given_name",
    "family_name", "first name", "last name", "full name",
}
_COMPANY_COLUMNS = {
    "company", "company_name", "companyname", "company name", "organization", "organisation",
    "organization_name", "organisation_name", "account", "account_name", "employer", "org",
    "business", "business_name",
}
_WEBSITE_SKIP = (
    "linkedin", "email", "source", "status", "has_", "is_", "score", "enriched", "age",
    "count", "tech", "title", "description", "industry",
)
_COUNTRY_COLUMNS = {"country", "country_name", "nation", "country/region", "country_region"}

# Header spellings seen in CRM and spreadsheet exports, and the one name the engine uses for each.
# Keys on the right are compared after header_key(): lower case, anything that is not a letter
# or a digit turned into "_". So "First Name", "first-name" and "FIRST_NAME" are the same key.
_HEADER_SYNONYMS = {
    "email": ("email", "e_mail", "email_address", "e_mail_address", "emailaddress", "email_id",
              "work_email", "business_email", "contact_email", "primary_email", "mail"),
    "first_name": ("first_name", "firstname", "first", "given_name", "fname", "forename"),
    "last_name": ("last_name", "lastname", "last", "surname", "family_name", "lname"),
    "name": ("name", "full_name", "fullname", "contact_name", "contact"),
    "company": ("company", "company_name", "companyname", "organization", "organisation",
                "organization_name", "organisation_name", "account_name", "account", "employer",
                "business_name"),
    "website": ("website", "web_site", "website_url", "company_website", "company_url", "homepage",
                "url", "company_domain", "company_domain_name"),
    "phone": ("phone", "phone_number", "phonenumber", "phone_no", "telephone", "tel",
              "work_phone", "business_phone", "direct_phone", "contact_number"),
    "title": ("title", "job_title", "jobtitle", "position", "designation", "job_role", "role"),
    "industry": ("industry", "sector", "vertical", "company_industry"),
    "city": ("city", "town"),
    "state": ("state", "province", "state_province", "state_region", "state_or_province"),
    "country": ("country", "country_name", "nation", "country_region"),
    "last_modified": ("last_modified", "last_modified_date", "lastmodifieddate", "date_modified",
                      "modified_date", "modified_at", "modified", "last_updated", "last_update",
                      "updated_at", "updated", "last_activity_date", "last_activity"),
    "created_at": ("created_at", "create_date", "created_date", "createddate", "date_created",
                   "created"),
    "employees": ("employees", "number_of_employees", "num_employees", "no_of_employees",
                  "employee_size", "company_size", "headcount"),
}
_HEADER_LOOKUP = {variant: canonical for canonical, variants in _HEADER_SYNONYMS.items() for variant in variants}


def header_key(col) -> str:
    """A header reduced to lower-case words joined by "_": "Last Modified Date" gives "last_modified_date"."""
    key = "".join(ch if ch.isalnum() else "_" for ch in str(col).strip().lower())
    while "__" in key:
        key = key.replace("__", "_")
    return key.strip("_")


def canonical_header(col) -> str | None:
    """The engine's name for a well-known header, or None when the header is not a known spelling."""
    return _HEADER_LOOKUP.get(header_key(col))


def standardize_headers(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    """Rename well-known header spellings to the names the engine uses.

    "First Name" becomes "first_name", "Company Name" becomes "company", and so on.
    A column is only renamed when the target name is free, so two columns can never
    collapse into one and no data is lost. Columns that are not recognised keep their
    name. Returns the frame and the {old name: new name} map of what was renamed.
    """
    taken = {str(c) for c in df.columns}
    renamed: dict[str, str] = {}
    for col in df.columns:
        target = canonical_header(col)
        if target is None or str(col) == target or target in taken:
            continue
        renamed[col] = target
        taken.add(target)
    if renamed:
        df = df.rename(columns=renamed)
    return df, {str(old): new for old, new in renamed.items()}


def is_filled(val) -> bool:
    """True when a cell holds something other than nothing, NaN or blank space."""
    if val is None:
        return False
    try:
        if pd.isna(val):
            return False
    except (TypeError, ValueError):
        pass
    return str(val).strip() != ""


def text(val) -> str:
    """The cell as stripped text, or an empty string when it is not filled."""
    return str(val).strip() if is_filled(val) else ""


# One address shape for every step: dots only between name parts, domain labels that do not
# start or end with a hyphen, a letters-only (or punycode) ending.
_EMAIL_SYNTAX = re.compile(
    r"^[A-Za-z0-9!#$%&'*+/=?^_`{|}~\-]+(?:\.[A-Za-z0-9!#$%&'*+/=?^_`{|}~\-]+)*"
    r"@(?:[A-Za-z0-9](?:[A-Za-z0-9\-]{0,61}[A-Za-z0-9])?\.)+(?:[A-Za-z]{2,}|xn--[A-Za-z0-9\-]{2,})$"
)


def is_email_syntax(val) -> bool:
    """True for a well-formed email address. Says nothing about whether the mailbox exists."""
    return bool(_EMAIL_SYNTAX.match(text(val)))


def is_text_column(series: pd.Series) -> bool:
    """True for columns that hold text (object dtype or the pandas string dtype)."""
    return bool(pd.api.types.is_object_dtype(series.dtype) or pd.api.types.is_string_dtype(series.dtype))


def is_derived(col) -> bool:
    """True when the column was added by this engine rather than supplied in the data."""
    name = str(col)
    lower = name.lower()
    return name in ENGINE_COLUMNS or lower.endswith(DERIVED_SUFFIXES) or lower.startswith(DERIVED_PREFIXES)


def source_columns(df: pd.DataFrame) -> list[str]:
    """Columns that came with the data."""
    return [c for c in df.columns if not is_derived(c)]


def email_columns(df: pd.DataFrame) -> list[str]:
    """Columns that hold raw email addresses."""
    found = []
    for col in df.columns:
        lower = str(col).lower()
        if lower in _EMAIL_NAMES:
            found.append(col)
            continue
        if "email" not in lower and "e-mail" not in lower:
            continue
        if is_derived(col) or any(token in lower for token in _EMAIL_SKIP):
            continue
        values = df[col].dropna().astype(str).head(200)
        if len(values) and values.str.contains("@", regex=False).mean() < 0.5:
            continue
        found.append(col)
    return found


def primary_email_column(df: pd.DataFrame, prefer_normalized: bool = True) -> str | None:
    """The main email column. With ``prefer_normalized`` the cleaned copy wins when it exists."""
    cols = email_columns(df)
    if not cols:
        return None
    if prefer_normalized and f"{cols[0]}_normalized" in df.columns:
        return f"{cols[0]}_normalized"
    return cols[0]


def phone_columns(df: pd.DataFrame) -> list[str]:
    """Columns that hold raw phone numbers."""
    found = []
    for col in df.columns:
        lower = str(col).lower()
        if not any(k in lower for k in ("phone", "mobile", "telephone", "cell")) and lower not in ("tel", "fax"):
            continue
        if is_derived(col) or any(token in lower for token in _PHONE_SKIP):
            continue
        found.append(col)
    return found


def person_name_columns(df: pd.DataFrame) -> list[str]:
    """Columns that hold a person's name (never company, file or user names)."""
    return [c for c in df.columns if str(c).lower() in _PERSON_NAME_COLUMNS]


def company_columns(df: pd.DataFrame) -> list[str]:
    """Columns that hold a raw company name."""
    return [c for c in df.columns if str(c).lower() in _COMPANY_COLUMNS]


def website_columns(df: pd.DataFrame) -> list[str]:
    """Columns that hold a website address or company domain."""
    found = []
    for col in df.columns:
        lower = str(col).lower()
        named = any(k in lower for k in ("website", "domain")) or lower in ("url", "web", "site", "homepage", "company_url")
        if not named or is_derived(col) or any(token in lower for token in _WEBSITE_SKIP):
            continue
        found.append(col)
    return found


def country_columns(df: pd.DataFrame) -> list[str]:
    """Columns that hold a country."""
    return [c for c in df.columns if str(c).lower() in _COUNTRY_COLUMNS]


def title_column(df: pd.DataFrame) -> str | None:
    """The column that holds the raw job title."""
    names = {str(c).lower(): c for c in df.columns}
    for exact in ("title", "job_title", "jobtitle", "job title", "position", "role", "designation"):
        if exact in names:
            return names[exact]
    for col in df.columns:
        lower = str(col).lower()
        if is_derived(col) or lower.startswith("title_") or "website" in lower or "page" in lower:
            continue
        if any(k in lower for k in ("job_title", "jobtitle", "title", "position")):
            return col
    return None


def date_column(df: pd.DataFrame, preferred: list[str] | None = None) -> str | None:
    """The column that says when a record was last touched."""
    names = {str(c).lower(): c for c in df.columns}
    for wanted in (preferred or []) + [
        "last_modified", "last_modified_date", "lastmodifieddate", "updated_at", "modified_at",
        "last_updated", "last_activity", "last_activity_date", "last_contacted", "created_at",
        "created_date", "createddate", "created",
    ]:
        if wanted.lower() in names:
            return names[wanted.lower()]
    return None


def as_percent(score) -> float | None:
    """Read a score as 0 to 100. Fractions (0 to 1, as ``icp_score`` is stored) are scaled up."""
    try:
        value = float(score)
    except (TypeError, ValueError):
        return None
    if value != value:  # NaN
        return None
    return value * 100 if 0 <= value <= 1 else value


_SENIORITY_KEYS = {
    "c_level": "c_level", "clevel": "c_level", "c_suite": "c_level", "executive": "c_level",
    "vp": "vp", "vice_president": "vp", "director": "director", "manager": "manager",
    "senior": "senior", "mid": "mid", "junior": "junior", "entry": "junior", "intern": "junior",
    "individual_contributor": "mid", "ic": "mid",
}


def seniority_key(label) -> str | None:
    """One spelling for seniority labels: "C-Level", "c-level" and "c_level" all give "c_level"."""
    if not is_filled(label):
        return None
    key = str(label).strip().lower().replace("-", "_").replace(" ", "_")
    return _SENIORITY_KEYS.get(key, key)


def parse_dates(series: pd.Series) -> pd.Series:
    """Parse a column of dates in mixed formats. Unreadable values become NaT. No timezone."""
    parsed = pd.to_datetime(series, errors="coerce", utc=True, format="mixed")
    return parsed.dt.tz_localize(None)
