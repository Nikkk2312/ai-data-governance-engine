"""AI-Readiness scoring engine: the 4-C rubric (Complete, Consistent, Connected, Current).

Each dimension scores 0 to 1 and the four are weighted into a composite.

- Complete: share of required fields that are filled, plus a small bonus for
  optional fields.
- Consistent: share of filled values that pass a format check (email, domain,
  phone, name casing). When a cleaned copy of a value exists
  (``email_normalized``, ``website_canonical``, ``phone_e164``) the cleaned copy
  is the one that is checked, so cleaning a list raises this score.
- Connected: can the record be joined to others? Company present, the email
  domain matches the company website, and the address or domain has been
  verified.
- Current: 1.0 up to 30 days old, falling in a straight line to 0.1 at the
  stale threshold (90 days), then on to 0 at twice the threshold.

Every record also gets ``score_reasons``: a short list of what held it back.
"""

from __future__ import annotations

import re
from datetime import datetime

import pandas as pd

from engine import columns as cols

SCORE_COLUMNS = ["completeness", "consistency", "connectedness", "currentness", "composite", "tier", "score_reasons"]

FRESH_DAYS = 30
NO_DATE_SCORE = 0.6

FREE_MAIL_DOMAINS = {
    "gmail.com", "googlemail.com", "yahoo.com", "yahoo.co.uk", "yahoo.co.in", "hotmail.com",
    "outlook.com", "live.com", "msn.com", "aol.com", "icloud.com", "me.com", "mac.com",
    "proton.me", "protonmail.com", "gmx.com", "gmx.de", "mail.com", "zoho.com", "yandex.com",
    "rediffmail.com", "qq.com", "163.com",
}

_DOMAIN_RE = re.compile(r"^(?:[a-z0-9](?:[a-z0-9\-]{0,61}[a-z0-9])?\.)+[a-z]{2,}$")
_E164_RE = re.compile(r"^\+\d{8,15}$")

_FIELD_ALIASES = {
    "email": ["email", "email_address", "work_email", "business_email", "e-mail", "mail", "contact_email"],
    "first_name": ["first_name", "firstname", "first", "given_name"],
    "last_name": ["last_name", "lastname", "last", "surname", "family_name"],
    "company": ["company", "company_name", "organization", "organisation", "account", "account_name", "employer"],
    "domain": ["domain", "website", "company_domain", "url", "web", "homepage", "company_url",
               "domain_canonical", "website_canonical"],
    "phone": ["phone", "phone_number", "mobile", "telephone", "work_phone", "mobile_phone", "tel", "cell"],
    "title": ["title", "job_title", "jobtitle", "position", "role", "designation"],
    "industry": ["industry", "sector", "vertical"],
    "city": ["city", "town", "location"],
    "country": ["country", "country_name", "nation"],
}
_FULL_NAME_COLUMNS = ("full_name", "fullname", "name", "contact_name")


def _lower_index(row: pd.Series) -> dict[str, str]:
    return {str(c).lower(): c for c in row.index}


def _field_filled(row: pd.Series, field: str, names: dict[str, str]) -> bool:
    """Is a logical field filled? Understands common spellings of the column name."""
    if field in row.index:
        return cols.is_filled(row[field])
    key = field.lower()
    if key in names:
        return cols.is_filled(row[names[key]])
    for alias in _FIELD_ALIASES.get(key, []):
        if alias in names and cols.is_filled(row[names[alias]]):
            return True
    if key in ("first_name", "last_name"):
        for full in _FULL_NAME_COLUMNS:
            if full in names and cols.is_filled(row[names[full]]):
                words = cols.text(row[names[full]]).split()
                return len(words) >= (1 if key == "first_name" else 2)
    return False


def score_completeness(row: pd.Series, required_fields: list[str], bonus_fields: list[str]) -> float:
    """Score based on how many required/bonus fields are filled."""
    if not required_fields:
        return 1.0

    names = _lower_index(row)
    required_filled = sum(1 for f in required_fields if _field_filled(row, f, names))
    required_score = required_filled / len(required_fields)

    bonus_score = 0.0
    if bonus_fields:
        bonus_filled = sum(1 for f in bonus_fields if _field_filled(row, f, names))
        bonus_score = bonus_filled / len(bonus_fields) * 0.2  # Bonus contributes up to 20% extra

    return min(1.0, required_score + bonus_score)


def _missing_fields(row: pd.Series, fields: list[str]) -> list[str]:
    names = _lower_index(row)
    return [f for f in fields if not _field_filled(row, f, names)]


def _raw_columns(row: pd.Series, kind: str) -> list[str]:
    """Names of the source columns of one kind, judged by name only."""
    found = []
    for col in row.index:
        lower = str(col).lower()
        if cols.is_derived(col):
            continue
        if kind == "email":
            if lower in cols._EMAIL_NAMES or (
                ("email" in lower or "e-mail" in lower) and not any(t in lower for t in cols._EMAIL_SKIP)
            ):
                found.append(col)
        elif kind == "domain":
            named = any(k in lower for k in ("website", "domain")) or lower in ("url", "web", "site", "homepage", "company_url")
            if named and not any(t in lower for t in cols._WEBSITE_SKIP):
                found.append(col)
        elif kind == "phone":
            named = any(k in lower for k in ("phone", "mobile", "telephone", "cell")) or lower in ("tel", "fax")
            if named and not any(t in lower for t in cols._PHONE_SKIP):
                found.append(col)
        elif kind == "name":
            if lower in ("first_name", "last_name", "firstname", "lastname", "first", "last", "surname",
                         "given_name", "family_name"):
                found.append(col)
    return found


def _consistency_checks(row: pd.Series, checks: list[str]) -> list[tuple[str, bool]]:
    """Run each format check on each filled value. Returns (label, passed) pairs."""
    results: list[tuple[str, bool]] = []

    for check in checks:
        if check == "email_format":
            for col in _raw_columns(row, "email"):
                cleaned = f"{col}_normalized"
                val = row[cleaned] if cleaned in row.index and cols.is_filled(row[cleaned]) else row[col]
                if cols.is_filled(val):
                    results.append((f"{col} is not a valid address", cols.is_email_syntax(val)))

        elif check == "domain_format":
            for col in _raw_columns(row, "domain"):
                if not cols.is_filled(row[col]):
                    continue
                cleaned = f"{col}_canonical"
                if cleaned in row.index:
                    ok = cols.is_filled(row[cleaned]) and bool(_DOMAIN_RE.match(cols.text(row[cleaned])))
                else:
                    ok = bool(_DOMAIN_RE.match(cols.text(row[col])))
                results.append((f"{col} is not a clean domain", ok))

        elif check == "name_casing":
            for col in _raw_columns(row, "name"):
                val = cols.text(row[col])
                if val:
                    ok = not val.isupper() and not val.islower() and val[0].isupper()
                    results.append((f"{col} has odd casing", ok))

        elif check == "phone_format":
            for col in _raw_columns(row, "phone"):
                if not cols.is_filled(row[col]):
                    continue
                valid_col, e164_col = f"{col}_valid", f"{col}_e164"
                if valid_col in row.index and cols.is_filled(row[valid_col]):
                    ok = str(row[valid_col]).strip().lower() == "true"
                elif e164_col in row.index:
                    ok = bool(_E164_RE.match(cols.text(row[e164_col])))
                else:
                    digits = re.sub(r"[\s\-\.\(\)]", "", cols.text(row[col]))
                    ok = bool(_E164_RE.match(digits))
                results.append((f"{col} is not in international format", ok))

    return results


def score_consistency(row: pd.Series, checks: list[str]) -> float:
    """Score format consistency (valid email format, proper casing, etc.)."""
    if not checks:
        return 1.0
    results = _consistency_checks(row, checks)
    if not results:
        return 1.0
    return sum(1 for _, ok in results if ok) / len(results)


def _email_domain(row: pd.Series) -> str:
    for col in _raw_columns(row, "email"):
        cleaned = f"{col}_normalized"
        val = row[cleaned] if cleaned in row.index and cols.is_filled(row[cleaned]) else row[col]
        value = cols.text(val).lower()
        if "@" in value:
            return value.rsplit("@", 1)[1]
    return ""


def _website_domain(row: pd.Series) -> tuple[bool, str]:
    """(does the list have a website column, this record's website domain)."""
    has_column = False
    for col in _raw_columns(row, "domain"):
        has_column = True
        cleaned = f"{col}_canonical"
        if cleaned in row.index:
            value = cols.text(row[cleaned]).lower()
        else:
            value = cols.text(row[col]).lower()
            value = re.sub(r"^https?://", "", value).split("/")[0]
            value = value[4:] if value.startswith("www.") else value
        if value:
            return True, value
    return has_column, ""


def _same_site(email_domain: str, site_domain: str) -> bool:
    return bool(email_domain and site_domain) and (
        email_domain == site_domain
        or email_domain.endswith("." + site_domain)
        or site_domain.endswith("." + email_domain)
    )


def _connectedness_checks(row: pd.Series, checks: list[str]) -> list[tuple[str, float]]:
    """Returns (label, points 0 to 1) per check."""
    results: list[tuple[str, float]] = []
    names = _lower_index(row)

    for check in checks:
        if check == "has_company_match":
            results.append(("no company name", 1.0 if _field_filled(row, "company", names) else 0.0))

        elif check == "email_domain_matches_company":
            email_domain = _email_domain(row)
            has_site_column, site_domain = _website_domain(row)
            if has_site_column:
                if not email_domain or not site_domain:
                    results.append(("email or website missing, so they cannot be matched", 0.0))
                else:
                    results.append(("email domain differs from the company website",
                                    1.0 if _same_site(email_domain, site_domain) else 0.0))
            else:
                # No website in the list: a business email domain is still a usable join key
                ok = bool(email_domain) and email_domain not in FREE_MAIL_DOMAINS
                results.append(("no business email domain to join on", 1.0 if ok else 0.0))

        elif check == "has_enrichment_source":
            failed = False
            verified = False
            nothing_to_verify = False
            category = cols.text(row[names["email_category"]]).lower() if "email_category" in names else ""
            if category in ("valid", "catch-all"):
                verified = True
            elif category in ("invalid", "disposable"):
                failed = True
            elif category == "missing":
                nothing_to_verify = True
            for flag in ("has_mx", "domain_live"):
                if flag in names and cols.is_filled(row[names[flag]]):
                    if str(row[names[flag]]).strip().lower() == "true":
                        verified = True
                    else:
                        failed = True
            for filled in ("wikidata_id", "enrichment_source", "enriched_at"):
                if filled in names and cols.is_filled(row[names[filled]]):
                    verified = True
            if verified:
                results.append(("verified", 1.0))
            elif failed:
                results.append(("email or domain failed verification", 0.0))
            elif nothing_to_verify:
                results.append(("no email address to verify", 0.0))
            else:
                # Nothing has been verified yet, or the check could not reach DNS: neutral, not a penalty
                results.append(("email and domain not verified yet", 0.5))

    return results


def score_connectedness(row: pd.Series, checks: list[str]) -> float:
    """Score how well the record links to other entities."""
    if not checks:
        return 1.0
    results = _connectedness_checks(row, checks)
    if not results:
        return 0.5
    return min(1.0, sum(points for _, points in results) / len(results))


def _record_age_days(row: pd.Series, date_fields: list[str], now: datetime | None = None) -> float | None:
    now = now or datetime.now()
    for field in date_fields:
        if field in row.index and cols.is_filled(row[field]):
            parsed = pd.to_datetime(row[field], errors="coerce", utc=True)
            if pd.isna(parsed):
                continue
            return (pd.Timestamp(now) - parsed.tz_localize(None)).total_seconds() / 86400
    return None


def currentness_from_age(age_days: float | None, stale_threshold_days: int = 90) -> float:
    """Freshness curve. 1.0 up to 30 days, straight line to 0.1 at the threshold, 0 at twice the threshold."""
    if age_days is None:
        return NO_DATE_SCORE
    stale = max(float(stale_threshold_days), 1.0)
    fresh = min(float(FRESH_DAYS), stale / 3)
    if age_days <= fresh:
        return 1.0
    if age_days <= stale:
        return round(1.0 - 0.9 * (age_days - fresh) / (stale - fresh), 4)
    if age_days <= stale * 2:
        return round(0.1 * (1 - (age_days - stale) / stale), 4)
    return 0.0


def score_currentness(row: pd.Series, stale_threshold_days: int, date_fields: list[str]) -> float:
    """Score based on record freshness. A record with no readable date gets a neutral 0.6."""
    return currentness_from_age(_record_age_days(row, date_fields), stale_threshold_days)


def score_record(row: pd.Series, rubric_config: dict) -> dict:
    """Compute the full 4-C score for a single record, with the reasons behind it."""
    completeness_cfg = rubric_config.get("completeness", {})
    consistency_cfg = rubric_config.get("consistency", {})
    connected_cfg = rubric_config.get("connectedness", {})
    current_cfg = rubric_config.get("currentness", {})

    required = completeness_cfg.get("required_fields", [])
    bonus = completeness_cfg.get("bonus_fields", [])
    stale_days = current_cfg.get("stale_threshold_days", 90)
    date_fields = current_cfg.get("date_fields", [])

    consistency_results = _consistency_checks(row, consistency_cfg.get("checks", []))
    connected_results = _connectedness_checks(row, connected_cfg.get("checks", []))
    age = _record_age_days(row, date_fields)

    scores = {
        "completeness": score_completeness(row, required, bonus),
        "consistency": (sum(1 for _, ok in consistency_results if ok) / len(consistency_results))
        if consistency_results else 1.0,
        "connectedness": (min(1.0, sum(p for _, p in connected_results) / len(connected_results))
                          if connected_results else (1.0 if not connected_cfg.get("checks") else 0.5)),
        "currentness": currentness_from_age(age, stale_days),
    }

    # Weighted composite
    weights = {
        "completeness": completeness_cfg.get("weight", 0.30),
        "consistency": consistency_cfg.get("weight", 0.25),
        "connectedness": connected_cfg.get("weight", 0.25),
        "currentness": current_cfg.get("weight", 0.20),
    }

    composite = sum(scores[k] * weights[k] for k in scores)
    scores = {k: round(float(v), 4) for k, v in scores.items()}
    scores["composite"] = round(composite, 4)

    reasons: list[str] = []
    missing = _missing_fields(row, required)
    if missing:
        reasons.append("missing " + ", ".join(missing))
    reasons.extend(label for label, ok in consistency_results if not ok)
    reasons.extend(label for label, points in connected_results if points < 1.0)
    if age is None:
        if date_fields:
            reasons.append("no last-modified date")
    elif age > stale_days:
        reasons.append(f"stale: last touched {int(age)} days ago")
    elif age > FRESH_DAYS:
        reasons.append(f"ageing: last touched {int(age)} days ago")
    scores["reasons"] = reasons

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
    """Score every record in the dataset and append score columns.

    Safe to run more than once: earlier score columns are replaced, not duplicated.
    """
    scoring_cfg = (config or {}).get("scoring", {})
    rubric = scoring_cfg.get("rubric", {})
    tiers = scoring_cfg.get("tiers", {})

    df = df.loc[:, ~df.columns.duplicated()]
    df = df.drop(columns=[c for c in SCORE_COLUMNS if c in df.columns]).reset_index(drop=True)

    scores_data = []
    for _, row in df.iterrows():
        record_scores = score_record(row, rubric)
        record_scores["tier"] = assign_tier(record_scores["composite"], tiers)
        record_scores["score_reasons"] = "; ".join(record_scores.pop("reasons"))
        scores_data.append(record_scores)

    scores_df = pd.DataFrame(scores_data, columns=SCORE_COLUMNS, index=df.index)
    return pd.concat([df, scores_df], axis=1)
