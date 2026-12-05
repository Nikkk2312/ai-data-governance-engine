"""Data documentation: describe a dataset and its columns from the data itself.

Counts, fill rates and value statistics are measured. The meaning of a
column ("semantic_type") is a guess from the words in its name and from its
type, so it can be wrong. Links between columns are checked against the data
where that is possible and are marked as a guess where it is not.
"""

from __future__ import annotations

import re
from datetime import datetime

import pandas as pd

from engine import columns as cols

# Run-together names split into their words.
_COMPOUNDS = {
    "emailaddress": ("email", "address"), "firstname": ("first", "name"), "lastname": ("last", "name"),
    "fullname": ("full", "name"), "jobtitle": ("job", "title"), "companyname": ("company", "name"),
    "phonenumber": ("phone", "number"), "createdat": ("created", "at"), "updatedat": ("updated", "at"),
    "createddate": ("created", "date"), "modifieddate": ("modified", "date"),
    "lastmodifieddate": ("last", "modified", "date"), "annualrevenue": ("annual", "revenue"),
    "numberofemployees": ("number", "of", "employees"), "leadsource": ("lead", "source"),
    "lifecyclestage": ("lifecycle", "stage"), "zipcode": ("zip", "code"), "postalcode": ("postal", "code"),
}

_SOCIAL_WORDS = {"linkedin", "twitter", "facebook", "instagram", "github"}
_EMAIL_SIDE_WORDS = {
    "status", "valid", "category", "score", "opt", "optin", "optout", "consent", "bounce", "bounced",
    "count", "domain", "verified", "type", "source", "sent", "open", "opened", "click", "clicked",
    "date", "provider", "risk", "quality", "check", "reason", "note", "pattern", "format",
}
_PHONE_SIDE_WORDS = {"type", "valid", "country", "carrier", "status", "score", "verified", "format"}
_COMPANY_WORDS = {"company", "organization", "organisation", "org", "employer", "business"}
_COMPANY_EXTRA_WORDS = {"name", "legal", "parent", "current", "account"}
_PII_WORDS = {"ssn", "dob", "passport", "birth", "birthday"}


def _name_words(col_name) -> list[str]:
    """The words in a column name: "Job_Title", "jobTitle" and "jobtitle" all give [job, title]."""
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(col_name))
    words = []
    for word in re.findall(r"[a-z0-9]+", spaced.lower()):
        words.extend(_COMPOUNDS.get(word, (word,)))
    return words


def _rate(part, whole) -> float:
    return round(float(part) / whole, 3) if whole else 0.0


def _null_rate(series: pd.Series) -> float:
    """Share of missing cells. 0.0 for a column with no rows (never NaN)."""
    return _rate(series.isna().sum(), len(series))


def _unique_count(series: pd.Series) -> int:
    try:
        return int(series.nunique())
    except TypeError:  # cells that cannot be hashed, such as lists
        return int(series.dropna().map(str).nunique())


def _duplicate_rows(df: pd.DataFrame) -> int:
    try:
        return int(df.duplicated().sum())
    except TypeError:
        return int(df.astype(str).duplicated().sum())


def generate_dataset_documentation(df: pd.DataFrame, name: str = "dataset") -> dict:
    """Generate documentation for a dataset: measured stats plus guessed column meanings."""
    doc = {
        "name": name,
        "generated_at": datetime.now().isoformat(),
        "overview": _generate_overview(df),
        "columns": _document_columns(df),
        "quality_summary": _quality_summary(df),
        "relationships": _detect_relationships(df),
        "usage_notes": _generate_usage_notes(df),
    }
    return doc


def _generate_overview(df: pd.DataFrame) -> dict:
    """Generate dataset overview."""
    total_cells = len(df) * len(df.columns)
    return {
        "description": f"Dataset with {len(df)} records and {len(df.columns)} fields",
        "row_count": len(df),
        "column_count": len(df.columns),
        "memory_mb": round(float(df.memory_usage(deep=True).sum()) / 1024 / 1024, 2),
        "completeness": round(1 - int(df.isna().sum().sum()) / total_cells, 3) if total_cells > 0 else 0,
        "duplicate_rows": _duplicate_rows(df),
        "column_types": {str(k): int(v) for k, v in df.dtypes.value_counts().items()},
    }


def _document_columns(df: pd.DataFrame) -> list[dict]:
    """Document each column with stats and inferred semantics."""
    columns = []

    for position, col in enumerate(df.columns):
        series = df.iloc[:, position]
        doc = {
            "name": col,
            "dtype": str(series.dtype),
            "null_count": int(series.isna().sum()),
            "null_rate": _null_rate(series),
            "unique_count": _unique_count(series),
            "semantic_type": _infer_semantic_type(col, series),
            "description": _generate_column_description(col, series),
        }

        # Add sample values
        non_null = series.dropna()
        if len(non_null) > 0:
            doc["sample_values"] = [str(v) for v in non_null.head(3).tolist()]

        # Numeric stats
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            numeric = pd.to_numeric(non_null, errors="coerce").dropna()
            if len(numeric) > 0:
                doc["stats"] = {
                    "min": round(float(numeric.min()), 2),
                    "max": round(float(numeric.max()), 2),
                    "mean": round(float(numeric.mean()), 2),
                    "median": round(float(numeric.median()), 2),
                }

        # String stats
        elif cols.is_text_column(series):
            str_vals = non_null.map(str)
            if len(str_vals) > 0:
                lengths = str_vals.str.len()
                counts = str_vals.value_counts()
                doc["stats"] = {
                    "avg_length": round(float(lengths.mean()), 1),
                    "max_length": int(lengths.max()),
                    "top_value": str(counts.index[0]) if len(counts) else None,
                }

        columns.append(doc)

    return columns


def _infer_semantic_type(col_name: str, series: pd.Series) -> str:
    """Guess what a column holds from the whole words in its name, then from its type.

    Whole words only: "linkedin" is not "link", "is_valid" and "confidence"
    are not "id", "account_name" is not "count" and "designation" is not
    "nation".
    """
    word_list = _name_words(col_name)
    words = set(word_list)

    def has(*options: str) -> bool:
        return any(option in words for option in options)

    if pd.api.types.is_bool_dtype(series) or (word_list and word_list[0] in ("is", "has")):
        return "boolean_flag"
    if words & _SOCIAL_WORDS:
        return "social_profile"
    if has("email", "mail") and not (words & _EMAIL_SIDE_WORDS):
        return "email_address"
    if has("phone", "tel", "telephone", "mobile", "cell", "fax") and not (words & _PHONE_SIDE_WORDS):
        return "phone_number"
    if has("url", "link", "website", "homepage"):
        return "url"
    if has("domain"):
        return "domain"
    if has("name") and has("first", "last", "full", "middle", "given", "family") or has("surname"):
        return "person_name"
    if words & _COMPANY_WORDS and not (words - _COMPANY_WORDS - _COMPANY_EXTRA_WORDS):
        return "organization"
    if words in ({"account"}, {"account", "name"}):
        return "organization"
    if has("title", "role", "position", "designation") and not has("website", "page"):
        return "job_title"
    if has("industry", "sector"):
        return "industry"
    if has("country", "nation", "state", "province", "region", "city", "town"):
        return "geography"
    if (has("date", "time", "timestamp", "datetime", "created", "updated", "modified")
            or pd.api.types.is_datetime64_any_dtype(series)):
        return "timestamp"
    if has("score", "rating"):
        return "metric"
    if has("id", "key", "uuid", "guid"):
        return "identifier"
    if has("revenue", "amount", "price"):
        return "currency"
    if has("count", "number", "employee", "employees", "headcount"):
        return "count"
    if has("tier", "level", "grade", "category", "status", "stage", "segment", "type"):
        return "category"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    return "text"


def _generate_column_description(col_name: str, series: pd.Series) -> str:
    """Generate a human-readable description for a column."""
    sem_type = _infer_semantic_type(col_name, series)
    unique_rate = _rate(_unique_count(series), len(series))
    null_rate = _null_rate(series)

    parts = []

    if sem_type == "email_address":
        parts.append("Contact email address")
    elif sem_type == "phone_number":
        parts.append("Phone/mobile number")
    elif sem_type == "person_name":
        parts.append("Person's name")
    elif sem_type == "organization":
        parts.append("Company/organization name")
    elif sem_type == "job_title":
        parts.append("Job title or role")
    elif sem_type == "metric":
        parts.append("Numeric score or rating")
    elif sem_type == "identifier":
        parts.append("Identifier")
    elif sem_type == "timestamp":
        parts.append("Date/time value")
    elif sem_type == "social_profile":
        parts.append("Social profile link or handle")
    elif sem_type == "boolean_flag":
        parts.append("Yes/no flag")
    else:
        parts.append(f"Field: {str(col_name).replace('_', ' ').title()}")

    if null_rate > 0.5:
        parts.append(f"(mostly empty: {null_rate:.0%} null)")
    elif null_rate > 0:
        parts.append(f"({null_rate:.0%} null)")

    if unique_rate > 0.95:
        parts.append("Nearly all values are unique")
    elif unique_rate < 0.01 and len(series) > 10:
        parts.append("Few distinct values")

    return ". ".join(parts)


def _quality_summary(df: pd.DataFrame) -> dict:
    """Generate quality summary."""
    total_cells = len(df) * len(df.columns)
    missing_per_column = df.isna().sum()
    missing = int(missing_per_column.sum())
    rows = len(df)

    return {
        "total_cells": total_cells,
        "missing_cells": missing,
        "completeness_rate": round(1 - missing / total_cells, 3) if total_cells > 0 else 0,
        "columns_fully_populated": int((missing_per_column == 0).sum()),
        "columns_mostly_empty": int((missing_per_column > rows * 0.5).sum()) if rows else 0,
        "duplicate_rows": _duplicate_rows(df),
    }


def _share_equal(left: list[str], right: list[str]) -> tuple[float, int]:
    """Share of rows where both sides are filled and equal, and how many rows had both."""
    both = [(a, b) for a, b in zip(left, right) if a and b]
    if not both:
        return 0.0, 0
    return sum(1 for a, b in both if a == b) / len(both), len(both)


def _detect_relationships(df: pd.DataFrame) -> list[dict]:
    """Likely links between columns.

    Each entry says how it was found: "basis" is "data_check" when the link
    was tested on the rows (with the "match_rate" seen), or "column_names"
    when it is only a guess from the names.
    """
    relationships = []

    def lowered(col) -> list[str]:
        return [cols.text(v).lower() for v in df[col]]

    # Email and domain
    email_col = cols.primary_email_column(df, prefer_normalized=False)
    domain_cols = [c for c in df.columns if "domain" in _name_words(c)]
    if email_col is not None and domain_cols:
        domain_col = domain_cols[0]
        email_domains = [e.rsplit("@", 1)[1] if "@" in e else "" for e in lowered(email_col)]
        domains = [d[4:] if d.startswith("www.") else d for d in lowered(domain_col)]
        share, compared = _share_equal(email_domains, domains)
        entry = {"type": "derived_from", "source": email_col, "target": domain_col}
        if compared and share >= 0.9:
            entry.update(basis="data_check", match_rate=round(share, 3),
                         description=f"Domain equals the domain part of the email in {share:.0%} of rows that have both")
        else:
            entry.update(type="possible_link", basis="column_names",
                         match_rate=round(share, 3) if compared else None,
                         description="Guessed from the column names. The data does not confirm it")
        relationships.append(entry)

    # Full name and first + last name
    by_words = {tuple(_name_words(c)): c for c in reversed(list(df.columns))}
    full_col = by_words.get(("full", "name"))
    first_col = by_words.get(("first", "name"))
    last_col = by_words.get(("last", "name"))
    if full_col is not None and first_col is not None:
        components = [c for c in (first_col, last_col) if c is not None]
        joined = [" ".join(part for part in parts if part)
                  for parts in zip(*(lowered(c) for c in components))]
        share, compared = _share_equal(lowered(full_col), joined)
        entry = {"type": "composed_of", "source": full_col, "components": components}
        if compared and share >= 0.9:
            entry.update(basis="data_check", match_rate=round(share, 3),
                         description=f"Full name equals the name parts joined in {share:.0%} of rows that have both")
        else:
            entry.update(type="possible_link", basis="column_names",
                         match_rate=round(share, 3) if compared else None,
                         description="Guessed from the column names. The data does not confirm it")
        relationships.append(entry)

    # Score and tier. This cannot be tested from the values alone, so it is always a guess.
    score_cols = [c for c in df.columns if "score" in _name_words(c)]
    tier_cols = [c for c in df.columns if "tier" in _name_words(c)]
    if score_cols and tier_cols:
        relationships.append({
            "type": "possible_link",
            "source": score_cols[0],
            "target": tier_cols[0],
            "basis": "column_names",
            "description": "Tier may come from score thresholds. Guessed from the column names, not checked",
        })

    return relationships


def _generate_usage_notes(df: pd.DataFrame) -> list[str]:
    """Generate usage notes and warnings."""
    notes = []

    if _duplicate_rows(df) > 0:
        notes.append("Contains duplicate rows: deduplicate before analysis")

    rows = len(df)
    missing_per_column = df.isna().sum()
    high_null_cols = [str(c) for c, missing in missing_per_column.items() if rows and missing > rows * 0.5]
    if high_null_cols:
        notes.append(f"Columns with >50% null: {', '.join(high_null_cols[:5])}")

    pii_cols = []
    named_pii = set(cols.email_columns(df)) | set(cols.phone_columns(df)) | set(cols.person_name_columns(df))
    for col in df.columns:
        if col in named_pii or set(_name_words(col)) & _PII_WORDS:
            pii_cols.append(str(col))
    if pii_cols:
        notes.append(f"Contains personal data fields: {', '.join(pii_cols[:5])}. Handle with care")

    if len(df) < 100:
        notes.append("Small dataset: statistics may not be reliable")

    return notes


def _markdown_cell(value) -> str:
    """Text that cannot break a markdown table row."""
    return str(value).replace("|", "\\|").replace("\n", " ")


def generate_data_dictionary(df: pd.DataFrame) -> str:
    """Generate a markdown data dictionary."""
    lines = ["# Data Dictionary\n"]
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
    lines.append(f"Records: {len(df)} | Columns: {len(df.columns)}\n")
    lines.append("| Column | Type | Semantic | Null% | Unique | Description |")
    lines.append("|--------|------|----------|-------|--------|-------------|")

    for position, col in enumerate(df.columns):
        series = df.iloc[:, position]
        sem = _infer_semantic_type(col, series)
        null_pct = f"{_null_rate(series):.0%}"
        unique = _unique_count(series)
        desc = _generate_column_description(col, series).split(".")[0]
        lines.append(f"| {_markdown_cell(col)} | {series.dtype} | {sem} | {null_pct} | {unique} "
                     f"| {_markdown_cell(desc)} |")

    return "\n".join(lines)
