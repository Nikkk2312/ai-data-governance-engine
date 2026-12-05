"""Deduplication engine: blocking, exact match, fuzzy match, review queue, survivorship.

How a duplicate is decided:

1. Exact match on a strong key (the normalised email by default) is merged.
2. Records that share a block (same email or same company domain) are compared
   by contact name, with the company name as a second check.
3. Similarity at or above ``auto_merge_threshold`` (92) is merged.
4. Similarity between ``review_threshold`` (75) and the auto-merge line is the
   gray zone. Those pairs are never merged silently: they go to the review
   queue, or to the local LLM when one is switched on and reachable.
5. When records are merged the most complete one survives (ties go to the most
   recently modified), and any field it is missing is filled from the others.

Two limits keep a worst-case list (thousands of near-identical records at a few
companies) from using up time and memory. A group of more than 1,000 records at
one company is compared in parts (``stats["large_groups_split"]``). The review
queue lists at most ``max_review_pairs`` pairs (2,000 unless the configuration
says otherwise); pairs found after that are counted in
``stats["review_pairs_not_listed"]`` and their records are kept unmerged.
"""

from __future__ import annotations

from array import array
from collections import defaultdict
from typing import Callable

import pandas as pd
from rapidfuzz import fuzz

DEFAULT_AUTO_MERGE_THRESHOLD = 92
DEFAULT_REVIEW_THRESHOLD = 75
DEFAULT_DATE_FIELDS = ["last_modified", "updated_at", "modified_at", "created_at"]

# Shared mailbox providers: two people with the same provider are not colleagues,
# so the provider domain must never be used to group records for comparison.
FREE_MAIL_DOMAINS = {
    "gmail.com", "googlemail.com", "yahoo.com", "yahoo.co.uk", "yahoo.co.in", "hotmail.com",
    "outlook.com", "live.com", "msn.com", "aol.com", "icloud.com", "me.com", "mac.com",
    "proton.me", "protonmail.com", "gmx.com", "gmx.de", "mail.com", "zoho.com", "yandex.com",
    "rediffmail.com", "qq.com", "163.com", "mailinator.com", "yopmail.com", "guerrillamail.com",
    # profile links are not company domains either
    "linkedin.com", "facebook.com", "twitter.com", "x.com", "instagram.com", "github.com",
}

# Above this size a block is split by the first letters of the name, to keep the
# number of pair comparisons bounded on very large single-company lists.
MAX_BLOCK_SIZE = 1000

# The review queue is read by a person. Past this many pairs the rest are counted,
# not listed, so a list of near-identical records cannot fill the memory.
DEFAULT_MAX_REVIEW_PAIRS = 2000

# Gray-zone pairs are noted as two record numbers and a score (16 bytes) until the
# walk is over. Past this many, a pair is counted without being noted.
MAX_GRAY_PAIRS_KEPT = 1_000_000

# Columns the engine adds. They are ignored when counting how complete a record is.
_DERIVED_SUFFIXES = ("_normalized", "_canonical", "_clean", "_standardized", "_e164", "_type", "_valid")
MERGED_COUNT_COLUMN = "merged_records"
ALT_EMAILS_COLUMN = "alt_emails"


def _is_filled(val) -> bool:
    if val is None:
        return False
    try:
        if pd.isna(val):
            return False
    except (TypeError, ValueError):
        pass
    return str(val).strip() != ""


def _text(val) -> str:
    return str(val).strip() if _is_filled(val) else ""


def build_blocks(df: pd.DataFrame, blocking_keys: list[str]) -> dict[str, list[int]]:
    """Group record indices into blocks by blocking key values.

    This avoids O(n^2) comparison by only comparing records that share
    a blocking key value (e.g., same domain or same normalized email).
    """
    blocks: dict[str, list[int]] = defaultdict(list)

    for key in blocking_keys:
        if key not in df.columns:
            continue
        for idx, val in df[key].items():
            text = _text(val).lower()
            if text and text not in FREE_MAIL_DOMAINS:
                blocks[f"{key}::{text}"].append(idx)

    # Only keep blocks with 2+ records (potential duplicates)
    return {k: v for k, v in blocks.items() if len(v) > 1}


def find_exact_duplicates(df: pd.DataFrame, match_fields: list[str]) -> list[set[int]]:
    """Find clusters of records that are exact matches on given fields."""
    clusters: list[set[int]] = []
    seen: set[int] = set()

    for field in match_fields:
        if field not in df.columns:
            continue
        keys = df[field].map(lambda v: _text(v).lower())
        groups = defaultdict(list)
        for idx, key in keys.items():
            if key:
                groups[key].append(idx)
        for indices in groups.values():
            if len(indices) > 1:
                cluster = set(indices) - seen
                if len(cluster) > 1:
                    clusters.append(cluster)
                    seen.update(cluster)

    return clusters


def find_fuzzy_duplicates(
    df: pd.DataFrame,
    blocks: dict[str, list[int]],
    fuzzy_fields: list[str],
    threshold: int = 85,
    algorithm: str = "token_sort_ratio",
) -> list[dict]:
    """Find fuzzy duplicate pairs within blocks.

    Every field in ``fuzzy_fields`` that exists is compared and the scores are
    averaged. Kept for callers that want a plain field-by-field comparison;
    :func:`deduplicate` uses the stricter name-first comparison below.
    """
    scorer = getattr(fuzz, algorithm, fuzz.token_sort_ratio)
    pairs: list[dict] = []
    seen_pairs: set[tuple[int, int]] = set()

    for block_key, indices in blocks.items():
        for i in range(len(indices)):
            for j in range(i + 1, len(indices)):
                idx_a, idx_b = indices[i], indices[j]
                pair_key = (min(idx_a, idx_b), max(idx_a, idx_b))
                if pair_key in seen_pairs:
                    continue

                scores = []
                for field in fuzzy_fields:
                    if field not in df.columns:
                        continue
                    val_a = _text(df.at[idx_a, field])
                    val_b = _text(df.at[idx_b, field])
                    if val_a and val_b:
                        scores.append(scorer(val_a.lower(), val_b.lower()))

                if scores:
                    avg_score = sum(scores) / len(scores)
                    if avg_score >= threshold:
                        seen_pairs.add(pair_key)
                        pairs.append({
                            "record_a": idx_a,
                            "record_b": idx_b,
                            "similarity": round(avg_score, 2),
                            "block": block_key,
                        })

    return pairs


# ---------------------------------------------------------------------------
# Column discovery
# ---------------------------------------------------------------------------

def _first_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for name in candidates:
        if name in df.columns:
            return name
    return None


def _name_series(df: pd.DataFrame) -> pd.Series | None:
    """Return one lower-cased 'first last' string per record, or None if the list has no names."""
    lower = {c.lower(): c for c in df.columns}
    first = lower.get("first_name") or lower.get("firstname") or lower.get("first")
    last = lower.get("last_name") or lower.get("lastname") or lower.get("last") or lower.get("surname")
    if first or last:
        parts = []
        for col in (first, last):
            if col:
                parts.append(df[col].map(_text))
        combined = parts[0]
        for extra in parts[1:]:
            combined = combined + " " + extra
        return combined.str.strip().str.lower()
    for candidate in ("full_name", "fullname", "name", "contact_name", "contact"):
        if candidate in lower:
            return df[lower[candidate]].map(_text).str.lower()
    return None


def _company_series(df: pd.DataFrame, configured: list[str] | None = None) -> pd.Series | None:
    candidates = [c for c in (configured or []) if c in df.columns]
    if not candidates:
        clean = [c for c in df.columns if c.endswith("_clean") and any(
            k in c.lower() for k in ("company", "organization", "organisation", "account", "org"))]
        raw = [c for c in df.columns if c.lower() in (
            "company", "company_name", "organization", "organisation", "account", "account_name", "employer")]
        candidates = clean or raw
    if not candidates:
        return None
    return df[candidates[0]].map(_text).str.lower()


def _domain_series(df: pd.DataFrame, email_col: str | None) -> pd.Series | None:
    """Company domain per record: a canonical domain column, else the email's domain."""
    canonical = [c for c in df.columns if c.endswith("_canonical")]
    preferred = [c for c in canonical if "domain" in c.lower()] + [c for c in canonical if "domain" not in c.lower()]
    domain = None
    for col in preferred:
        series = df[col].map(_text).str.lower()
        domain = series if domain is None else domain.where(domain != "", series)
    if email_col:
        from_email = df[email_col].map(lambda v: _text(v).lower().rsplit("@", 1)[1] if "@" in _text(v) else "")
        domain = from_email if domain is None else domain.where(domain != "", from_email)
    return domain


def _phone_series(df: pd.DataFrame) -> pd.Series | None:
    """Last ten digits of each record's phone number, for comparing numbers written differently."""
    from engine.columns import phone_columns

    phone_cols = phone_columns(df)
    if not phone_cols:
        return None
    col = f"{phone_cols[0]}_e164" if f"{phone_cols[0]}_e164" in df.columns else phone_cols[0]

    def digits(value) -> str:
        text_value = _text(value)
        if text_value.endswith(".0"):
            text_value = text_value[:-2]
        only = "".join(ch for ch in text_value if ch.isdigit())
        return only[-10:] if len(only) >= 7 else ""

    primary = df[col].map(digits)
    if col != phone_cols[0]:
        primary = primary.where(primary != "", df[phone_cols[0]].map(digits))
    return primary


def _email_column(df: pd.DataFrame, exact_fields: list[str]) -> str | None:
    for field in exact_fields:
        if field in df.columns and "email" in field.lower():
            return field
    normalized = [c for c in df.columns if "email" in c.lower() and c.endswith("_normalized")]
    if normalized:
        return normalized[0]
    return _first_column(df, ["email", "Email", "email_address", "work_email"])


# ---------------------------------------------------------------------------
# Survivorship
# ---------------------------------------------------------------------------

def _data_columns(df: pd.DataFrame) -> list[str]:
    """Columns that came with the data (not the ones this engine added)."""
    return [c for c in df.columns
            if not c.endswith(_DERIVED_SUFFIXES) and c not in (MERGED_COUNT_COLUMN, ALT_EMAILS_COLUMN)]


def _record_dates(df: pd.DataFrame, date_fields: list[str]) -> pd.Series:
    dates = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    for field in date_fields:
        if field in df.columns:
            parsed = pd.to_datetime(df[field], errors="coerce", utc=True, format="mixed").dt.tz_localize(None)
            dates = dates.fillna(parsed)
    return dates


def _rank_cluster(df: pd.DataFrame, cluster: list[int], strategy: str,
                  completeness: pd.Series, dates: pd.Series) -> list[int]:
    """Order a cluster best-first. The first index is the survivor."""
    def sort_key(idx):
        date = dates.at[idx]
        date_rank = date.value if pd.notna(date) else -1
        filled = int(completeness.at[idx])
        if strategy == "most_recent":
            return (-date_rank, -filled, idx)
        return (-filled, -date_rank, idx)

    return sorted(cluster, key=sort_key)


def merge_duplicates(
    df: pd.DataFrame,
    clusters: list[set[int]],
    strategy: str = "most_complete",
    date_fields: list[str] | None = None,
    audit=None,
    email_col: str | None = None,
) -> pd.DataFrame:
    """Merge duplicate clusters using survivorship rules.

    Strategies:
    - most_complete: the record with the most filled fields survives (ties: most recent).
    - most_recent: the most recently modified record survives (ties: most complete).

    Whichever record survives, every field it is missing is filled from the
    other records in its cluster, so merging never throws information away.
    Overlapping clusters are joined first (A=B and B=C means A=B=C).
    """
    merged, _ = _merge_clusters(df, clusters, strategy, date_fields, audit, email_col)
    return merged


def _merge_clusters(
    df: pd.DataFrame,
    clusters: list[set[int]],
    strategy: str = "most_complete",
    date_fields: list[str] | None = None,
    audit=None,
    email_col: str | None = None,
) -> tuple[pd.DataFrame, int]:
    """Merge clusters. Returns the merged frame and how many empty fields were filled."""
    df = df.copy()
    merged_groups = _union_clusters(clusters)
    if MERGED_COUNT_COLUMN not in df.columns:
        df[MERGED_COUNT_COLUMN] = 1
    df[MERGED_COUNT_COLUMN] = pd.to_numeric(df[MERGED_COUNT_COLUMN], errors="coerce").fillna(1).astype(int)

    if not merged_groups:
        return df.reset_index(drop=True), 0

    data_cols = _data_columns(df)
    completeness = df[data_cols].apply(lambda col: col.map(_is_filled)).sum(axis=1)
    dates = _record_dates(df, date_fields or DEFAULT_DATE_FIELDS)
    rows_to_drop: set[int] = set()
    fills = 0
    alt_emails: dict[int, list[str]] = {}

    for cluster in merged_groups:
        ranked = _rank_cluster(df, sorted(cluster), strategy, completeness, dates)
        survivor, others = ranked[0], ranked[1:]

        for col in df.columns:
            if col in (MERGED_COUNT_COLUMN, ALT_EMAILS_COLUMN):
                continue
            if _is_filled(df.at[survivor, col]):
                continue
            for other in others:
                value = df.at[other, col]
                if _is_filled(value):
                    df.at[survivor, col] = value
                    fills += 1
                    if audit is not None:
                        audit.log_merge(survivor, col, None, value)
                    break

        if email_col and email_col in df.columns:
            kept = _text(df.at[survivor, email_col]).lower()
            extras = []
            for other in others:
                other_email = _text(df.at[other, email_col]).lower()
                if other_email and other_email != kept and other_email not in extras:
                    extras.append(other_email)
            if extras:
                alt_emails[survivor] = extras

        df.at[survivor, MERGED_COUNT_COLUMN] = int(df.loc[ranked, MERGED_COUNT_COLUMN].sum())
        rows_to_drop.update(others)

    if alt_emails:
        if ALT_EMAILS_COLUMN not in df.columns:
            df[ALT_EMAILS_COLUMN] = None
        df[ALT_EMAILS_COLUMN] = df[ALT_EMAILS_COLUMN].astype(object)
        for idx, extras in alt_emails.items():
            existing = [e for e in _text(df.at[idx, ALT_EMAILS_COLUMN]).split("; ") if e]
            df.at[idx, ALT_EMAILS_COLUMN] = "; ".join(dict.fromkeys(existing + extras))

    return df.drop(index=list(rows_to_drop)).reset_index(drop=True), fills


def _union_clusters(clusters: list[set[int]]) -> list[set[int]]:
    """Join clusters that share a record (union-find)."""
    parent: dict[int, int] = {}

    def find(x: int) -> int:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for cluster in clusters:
        members = list(cluster)
        if len(members) < 2:
            continue
        root = find(members[0])
        for member in members[1:]:
            parent[find(member)] = root

    groups: dict[int, set[int]] = defaultdict(set)
    for member in parent:
        groups[find(member)].add(member)
    return [g for g in groups.values() if len(g) > 1]


# ---------------------------------------------------------------------------
# Lead-to-account matching and cross-object checks
# ---------------------------------------------------------------------------

def lead_to_account_match(
    leads_df: pd.DataFrame,
    accounts_df: pd.DataFrame | None = None,
    domain_field: str = "domain_canonical",
    company_field: str = "company_clean",
    threshold: int = 80,
) -> pd.DataFrame:
    """Match leads to accounts by domain and fuzzy company name.

    If accounts_df is None, auto-generate account groupings from the leads:
    leads that share a company domain get the same account id. Leads with no
    domain fall back to the cleaned company name. Free mailbox domains
    (gmail.com and similar) are never used as an account.
    """
    leads = leads_df.copy().reset_index(drop=True)
    leads["account_id"] = None
    leads["account_match_method"] = None
    leads["account_match_score"] = None

    if domain_field not in leads.columns:
        fallback = [c for c in leads.columns if c.endswith("_canonical")]
        if fallback:
            domain_field = fallback[0]
    if company_field not in leads.columns:
        fallback = [c for c in leads.columns if c.endswith("_clean") and "company" in c.lower()]
        if fallback:
            company_field = fallback[0]

    def _domain(row) -> str:
        value = _text(row.get(domain_field)).lower() if domain_field in row.index else ""
        return "" if value in FREE_MAIL_DOMAINS else value

    def _company(row) -> str:
        return _text(row.get(company_field)) if company_field in row.index else ""

    if accounts_df is not None:
        for idx, row in leads.iterrows():
            domain = _domain(row)
            company = _company(row)

            if domain and domain_field in accounts_df.columns:
                matches = accounts_df[accounts_df[domain_field].map(lambda v: _text(v).lower()) == domain]
                if len(matches) > 0:
                    leads.at[idx, "account_id"] = str(matches.index[0])
                    leads.at[idx, "account_match_method"] = "domain_exact"
                    leads.at[idx, "account_match_score"] = 100.0
                    continue

            if company and company_field in accounts_df.columns:
                best_score = 0
                best_idx = None
                for aidx, arow in accounts_df.iterrows():
                    acompany = _text(arow.get(company_field))
                    if acompany:
                        score = fuzz.token_sort_ratio(company.lower(), acompany.lower())
                        if score > best_score and score >= threshold:
                            best_score = score
                            best_idx = aidx

                if best_idx is not None:
                    leads.at[idx, "account_id"] = str(best_idx)
                    leads.at[idx, "account_match_method"] = "company_fuzzy"
                    leads.at[idx, "account_match_score"] = float(best_score)
    else:
        account_by_domain: dict[str, str] = {}
        account_names: dict[str, str] = {}
        counter = 0

        def _new_account() -> str:
            nonlocal counter
            counter += 1
            return f"ACCT-{counter:04d}"

        for idx, row in leads.iterrows():
            domain = _domain(row)
            company = _company(row).lower()

            if domain:
                if domain not in account_by_domain:
                    account_by_domain[domain] = _new_account()
                    if company:
                        account_names.setdefault(company, account_by_domain[domain])
                leads.at[idx, "account_id"] = account_by_domain[domain]
                leads.at[idx, "account_match_method"] = "domain_group"
                leads.at[idx, "account_match_score"] = 100.0
                continue

            if not company:
                continue

            if company in account_names:
                leads.at[idx, "account_id"] = account_names[company]
                leads.at[idx, "account_match_method"] = "company_exact"
                leads.at[idx, "account_match_score"] = 100.0
                continue

            best_score, best_name = 0, None
            for known in account_names:
                score = fuzz.token_sort_ratio(company, known)
                if score > best_score:
                    best_score, best_name = score, known
            if best_name is not None and best_score >= threshold:
                leads.at[idx, "account_id"] = account_names[best_name]
                leads.at[idx, "account_match_method"] = "company_fuzzy"
                leads.at[idx, "account_match_score"] = float(best_score)
            else:
                account_names[company] = _new_account()
                leads.at[idx, "account_id"] = account_names[company]
                leads.at[idx, "account_match_method"] = "company_group"
                leads.at[idx, "account_match_score"] = 100.0

    return leads


def cross_object_dedupe(
    df: pd.DataFrame,
    match_fields: list[str],
    threshold: int = 85,
) -> list[dict]:
    """Find potential duplicate records across different object types or sources."""
    pairs = []

    source_col = None
    for col in df.columns:
        if col.lower() in ("source", "data_source", "object_type", "record_type"):
            source_col = col
            break

    fields = [f for f in match_fields if f in df.columns]
    if not fields:
        return pairs
    values = {f: df[f].map(lambda v: _text(v).lower()).tolist() for f in fields}

    for i in range(len(df)):
        for j in range(i + 1, min(i + 100, len(df))):  # Limit comparisons
            scores = []
            for field in fields:
                val_a, val_b = values[field][i], values[field][j]
                if val_a and val_b:
                    scores.append(fuzz.token_sort_ratio(val_a, val_b))

            if scores:
                avg = sum(scores) / len(scores)
                if avg >= threshold:
                    pair_info = {
                        "record_a": i,
                        "record_b": j,
                        "similarity": round(avg, 2),
                    }
                    if source_col:
                        pair_info["source_a"] = _text(df.iloc[i][source_col]) or None
                        pair_info["source_b"] = _text(df.iloc[j][source_col]) or None
                    pairs.append(pair_info)

    return pairs


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def _pair_similarity(name_a: str, name_b: str, company_a: str, company_b: str,
                     has_names: bool, scorer) -> float | None:
    """Similarity of two records, or None when there is not enough to compare."""
    if company_a and company_b:
        # the same text always scores 100, which is the usual case inside one company
        company_score = 100.0 if company_a == company_b else scorer(company_a, company_b)
    else:
        company_score = None
    if has_names:
        if not name_a or not name_b:
            return None  # cannot tell two people apart without both names
        name_score = scorer(name_a, name_b)
        if company_score is not None and company_score < 80:
            return (name_score + company_score) / 2
        return name_score
    return company_score


def _split_large_blocks(blocks: dict[str, list[int]], key: list[str] | None) -> tuple[list[list[int]], int]:
    """Return the blocks to compare, and how many oversized blocks had to be split.

    No returned block holds more than ``MAX_BLOCK_SIZE`` records, so the number of
    pair comparisons grows with the size of the list, not with its square. An
    oversized block is split by the first two letters of ``key`` (the name). A
    part that is still too large is put in name order and cut into runs, so
    near-identical names stay next to each other.
    """
    result: list[list[int]] = []
    split = 0
    for indices in blocks.values():
        if len(indices) <= MAX_BLOCK_SIZE:
            result.append(indices)
            continue
        split += 1
        if key is None:
            parts = [indices]
        else:
            by_prefix: dict[str, list[int]] = defaultdict(list)
            for idx in indices:
                by_prefix[key[idx][:2]].append(idx)
            parts = list(by_prefix.values())
        for part in parts:
            if len(part) > MAX_BLOCK_SIZE:
                ordered = sorted(part, key=lambda idx: (key[idx], idx)) if key is not None else part
                for start in range(0, len(ordered), MAX_BLOCK_SIZE):
                    run = ordered[start:start + MAX_BLOCK_SIZE]
                    if len(run) > 1:
                        result.append(run)
            elif len(part) > 1:
                result.append(part)
    return result, split


def _display_record(df: pd.DataFrame, idx: int, fields: list[str]) -> dict:
    return {f: _text(df.at[idx, f]) for f in fields if f in df.columns and _text(df.at[idx, f])}


def limit_notes(stats: dict) -> list[str]:
    """Plain sentences about the two limits, for the web app and the command line.

    Empty when neither limit applied to the run that produced ``stats``.
    """
    notes = []
    not_listed = int(stats.get("review_pairs_not_listed") or 0)
    if not_listed:
        notes.append(
            f"The review queue lists at most {int(stats.get('max_review_pairs') or 0):,} unclear pairs. "
            f"{not_listed:,} more were found and are not listed. Their records were kept, not merged. "
            "The limit is deduplication.fuzzy.max_review_pairs in the configuration."
        )
    split = int(stats.get("large_groups_split") or 0)
    if split:
        groups = ("1 company group had more than {size:,} records and was" if split == 1
                  else f"{split:,} company groups had more than {{size:,}} records each and were")
        notes.append(
            groups.format(size=MAX_BLOCK_SIZE) + " compared in parts, in name order. "
            "Duplicates that fall in different parts are not found."
        )
    return notes


def deduplicate(
    df: pd.DataFrame,
    config: dict,
    audit=None,
    adjudicator: Callable[[dict, dict], dict] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Run the full deduplication pipeline. Returns the cleaned frame and stats.

    ``adjudicator`` is an optional function (record_a, record_b) -> {"same": bool
    or None, "confidence": float, "reason": str}. It is asked about gray-zone
    pairs only. Without it, or when it cannot decide, the pair goes to the
    review queue in ``stats["review_queue"]`` and both records are kept.
    """
    dedup_cfg = (config or {}).get("deduplication", {}) or {}
    exact_fields = dedup_cfg.get("exact_match_fields", ["email_normalized"])
    fuzzy_cfg = dedup_cfg.get("fuzzy", {}) or {}
    survivorship = dedup_cfg.get("survivorship", {}) or {}
    strategy = survivorship.get("strategy", "most_complete")
    date_fields = survivorship.get("date_fields", DEFAULT_DATE_FIELDS)
    auto_threshold = float(fuzzy_cfg.get("auto_merge_threshold", DEFAULT_AUTO_MERGE_THRESHOLD))
    review_threshold = float(fuzzy_cfg.get("review_threshold", DEFAULT_REVIEW_THRESHOLD))
    review_threshold = min(review_threshold, auto_threshold)
    scorer = getattr(fuzz, fuzzy_cfg.get("algorithm", "token_sort_ratio"), fuzz.token_sort_ratio)
    min_llm_confidence = float(fuzzy_cfg.get("llm_min_confidence", 0.8))
    try:
        max_review_pairs = max(0, int(fuzzy_cfg.get("max_review_pairs", DEFAULT_MAX_REVIEW_PAIRS)))
    except (TypeError, ValueError):
        max_review_pairs = DEFAULT_MAX_REVIEW_PAIRS

    df = df.reset_index(drop=True)
    stats = {
        "records_before": len(df),
        "exact_duplicate_clusters": 0,
        "fuzzy_duplicate_pairs": 0,
        "fuzzy_auto_merged": 0,
        "fuzzy_sent_to_review": 0,
        "llm_merged": 0,
        "records_merged": 0,
        "fields_filled_from_duplicates": 0,
        "review_queue": [],
        "auto_merge_threshold": auto_threshold,
        "review_threshold": review_threshold,
        "max_review_pairs": max_review_pairs,
        # gray-zone pairs found after the queue was full: counted, not listed, records kept
        "review_pairs_not_listed": 0,
        # groups of more than MAX_BLOCK_SIZE records at one company, compared in parts
        "large_groups_split": 0,
    }
    if df.empty:
        stats["records_after"] = 0
        return df, stats

    # Exact fields fall back to the raw email when the list has not been normalised yet
    email_col = _email_column(df, exact_fields)
    usable_exact = [f for f in exact_fields if f in df.columns]
    if not usable_exact and email_col:
        usable_exact = [email_col]

    # Phase 1: exact duplicates. A record sits in at most one exact cluster.
    clusters = find_exact_duplicates(df, usable_exact)
    stats["exact_duplicate_clusters"] = len(clusters)
    total = len(df)
    exact_group = [-1] * total

    # Records that belong together are kept as linked groups (union-find): one
    # number per record, not one stored set per matching pair.
    link = list(range(total))

    def root(idx: int) -> int:
        while link[idx] != idx:
            link[idx] = link[link[idx]]
            idx = link[idx]
        return idx

    for number, cluster in enumerate(clusters):
        members = sorted(cluster)
        for idx in members:
            exact_group[idx] = number
            link[root(idx)] = root(members[0])

    # Phase 2: fuzzy duplicates inside blocks
    review_pairs: list[dict] = []
    if fuzzy_cfg.get("enabled", True):
        names = _name_series(df)
        companies = _company_series(df, fuzzy_cfg.get("company_fields"))
        has_names = names is not None and bool((names != "").any())
        domain = _domain_series(df, email_col)
        emails = df[email_col].map(lambda v: _text(v).lower()) if email_col else None
        phones = _phone_series(df)

        block_frame = pd.DataFrame(index=df.index)
        if email_col:
            block_frame["email"] = df[email_col].map(lambda v: _text(v).lower())
        if domain is not None:
            block_frame["domain"] = domain
        if not has_names and companies is not None and domain is None:
            block_frame["company"] = companies

        # Plain lists: a cell lookup in a pandas Series costs far more than the comparison itself
        name_of = [_text(v) for v in names.tolist()] if names is not None else [""] * total
        company_of = [_text(v) for v in companies.tolist()] if companies is not None else [""] * total
        email_of = [_text(v) for v in emails.tolist()] if emails is not None else None
        phone_of = [_text(v) for v in phones.tolist()] if phones is not None else None
        sort_key = name_of if has_names else (company_of if companies is not None else None)
        can_compare = has_names or companies is not None

        # Gray-zone pairs are only noted during the walk (two record numbers and a score)
        # and decided after it, when every automatic merge is known.
        gray_a, gray_b, gray_score = array("i"), array("i"), array("d")
        gray_not_kept = 0

        # One list per blocking key already walked: the block each record was compared in.
        # A pair that shared a block under an earlier key is not compared a second time.
        walked: list[list[int]] = []
        for block_key in (list(block_frame.columns) if can_compare else []):
            blocks, split = _split_large_blocks(build_blocks(block_frame, [block_key]), sort_key)
            stats["large_groups_split"] += split
            block_of = [-1] * total
            for number, indices in enumerate(blocks):
                for idx in indices:
                    block_of[idx] = number
                for i, a in enumerate(indices):
                    name_a, company_a, exact_a = name_of[a], company_of[a], exact_group[a]
                    earlier_a = [(earlier, earlier[a]) for earlier in walked if earlier[a] != -1]
                    for b in indices[i + 1:]:
                        if exact_a != -1 and exact_a == exact_group[b]:
                            continue
                        if earlier_a and any(earlier[b] == block for earlier, block in earlier_a):
                            continue
                        similarity = _pair_similarity(name_a, name_of[b], company_a, company_of[b], has_names, scorer)
                        if similarity is None or similarity < review_threshold:
                            continue
                        stats["fuzzy_duplicate_pairs"] += 1

                        # Two different email addresses usually mean two mailboxes. Names alone
                        # are then not enough to merge without asking: a shared phone number is.
                        emails_differ = bool(email_of is not None and email_of[a] and email_of[b]
                                             and email_of[a] != email_of[b])
                        same_phone = bool(phone_of is not None and phone_of[a] and phone_of[a] == phone_of[b])
                        held_back = emails_differ and not same_phone

                        if similarity >= auto_threshold and not held_back:
                            link[root(a)] = root(b)
                            stats["fuzzy_auto_merged"] += 1
                        elif len(gray_a) < MAX_GRAY_PAIRS_KEPT:
                            gray_a.append(a)
                            gray_b.append(b)
                            gray_score.append(similarity)
                        else:
                            gray_not_kept += 1
            walked.append(block_of)

        # Gray zone: ask the adjudicator if there is one, else queue for review.
        display_fields = [c for c in _data_columns(df)][:12]
        display_values = {f: df[f].tolist() for f in display_fields} if df.columns.is_unique else None

        def shown(idx: int) -> dict:
            """The record as the review queue shows it: the first data columns that are filled."""
            if display_values is None:
                return _display_record(df, idx, display_fields)
            record = {}
            for field in display_fields:
                value = _text(display_values[field][idx])
                if value:
                    record[field] = value
            return record

        looked_at = 0
        for a, b, similarity in zip(gray_a, gray_b, gray_score):
            if root(a) == root(b):
                continue  # the two records are merged anyway through other pairs: nothing to decide
            if looked_at >= max_review_pairs:
                # Past the limit the pair is only counted. Both records are kept as they are.
                stats["review_pairs_not_listed"] += 1
                continue
            looked_at += 1
            record_a, record_b = shown(a), shown(b)
            decision = None
            if adjudicator is not None:
                try:
                    decision = adjudicator(record_a, record_b)
                except Exception as exc:  # the LLM must never break the pipeline
                    decision = {"same": None, "confidence": 0.0, "reason": f"adjudicator error: {exc}"}
            if decision and decision.get("same") is True and \
                    float(decision.get("confidence") or 0) >= min_llm_confidence:
                link[root(a)] = root(b)
                stats["llm_merged"] += 1
                continue
            if decision and decision.get("same") is False and \
                    float(decision.get("confidence") or 0) >= min_llm_confidence:
                continue
            review_pairs.append({
                "_a": a,
                "_b": b,
                "record_a": record_a,
                "record_b": record_b,
                "similarity": round(float(similarity), 1),
                "reason": (
                    "names match but the email addresses differ" if similarity >= auto_threshold
                    else "similar names, below the auto-merge line"
                ) + (f" (model note: {decision['reason']})"
                     if decision and decision.get("same") is not None and decision.get("reason") else ""),
            })
        stats["review_pairs_not_listed"] += gray_not_kept

    # A gray-zone pair needs no review if its two records end up merged anyway
    review_pairs = [
        {k: v for k, v in pair.items() if not k.startswith("_")}
        for pair in review_pairs
        if root(pair["_a"]) != root(pair["_b"])
    ]
    groups: dict[int, set[int]] = defaultdict(set)
    for idx in range(total):
        groups[root(idx)].add(idx)
    clusters = [group for group in groups.values() if len(group) > 1]

    # Phase 3: merge
    records_before = len(df)
    df, fills = _merge_clusters(df, clusters, strategy, date_fields, audit=audit, email_col=email_col)
    stats["fields_filled_from_duplicates"] = fills
    stats["records_merged"] = records_before - len(df)
    stats["records_after"] = len(df)
    stats["fuzzy_sent_to_review"] = len(review_pairs)
    stats["review_queue"] = review_pairs

    return df, stats
