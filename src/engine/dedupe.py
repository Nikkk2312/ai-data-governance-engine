"""Deduplication engine with blocking, exact match, and fuzzy matching."""

from __future__ import annotations

from collections import defaultdict

import pandas as pd
from rapidfuzz import fuzz


def build_blocks(df: pd.DataFrame, blocking_keys: list[str]) -> dict[str, list[int]]:
    """Group record indices into blocks by blocking key values.

    This avoids O(n^2) comparison by only comparing records that share
    a blocking key value (e.g., same domain or same normalized email).
    """
    blocks: dict[str, list[int]] = defaultdict(list)

    for idx, row in df.iterrows():
        for key in blocking_keys:
            if key in df.columns:
                val = row.get(key)
                if pd.notna(val) and str(val).strip():
                    block_key = f"{key}::{str(val).strip().lower()}"
                    blocks[block_key].append(idx)

    # Only keep blocks with 2+ records (potential duplicates)
    return {k: v for k, v in blocks.items() if len(v) > 1}


def find_exact_duplicates(df: pd.DataFrame, match_fields: list[str]) -> list[set[int]]:
    """Find clusters of records that are exact matches on given fields."""
    clusters: list[set[int]] = []
    seen: set[int] = set()

    for field in match_fields:
        if field not in df.columns:
            continue
        groups = df[df[field].notna()].groupby(field).groups
        for _, indices in groups.items():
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
    """Find fuzzy duplicate pairs within blocks."""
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

                # Compute similarity across fuzzy fields
                scores = []
                for field in fuzzy_fields:
                    if field not in df.columns:
                        continue
                    val_a = str(df.at[idx_a, field]) if pd.notna(df.at[idx_a, field]) else ""
                    val_b = str(df.at[idx_b, field]) if pd.notna(df.at[idx_b, field]) else ""
                    if val_a and val_b:
                        scores.append(scorer(val_a, val_b))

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


def merge_duplicates(df: pd.DataFrame, clusters: list[set[int]], strategy: str = "most_complete") -> pd.DataFrame:
    """Merge duplicate clusters using survivorship rules.

    Strategies:
    - most_complete: Keep the record with most non-null fields as the survivor.
    - most_recent: Keep the most recently modified record (requires date field).
    """
    rows_to_drop: set[int] = set()

    for cluster in clusters:
        if len(cluster) < 2:
            continue

        cluster_list = sorted(cluster)

        if strategy == "most_complete":
            # Score by non-null field count
            completeness = {
                idx: df.loc[idx].notna().sum() for idx in cluster_list
            }
            survivor = max(completeness, key=completeness.get)
        else:
            survivor = cluster_list[0]

        # Mark non-survivors for removal
        for idx in cluster_list:
            if idx != survivor:
                rows_to_drop.add(idx)

    return df.drop(index=list(rows_to_drop)).reset_index(drop=True)


def lead_to_account_match(
    leads_df: pd.DataFrame,
    accounts_df: pd.DataFrame | None = None,
    domain_field: str = "domain_canonical",
    company_field: str = "company_clean",
    threshold: int = 80,
) -> pd.DataFrame:
    """Match leads to accounts by domain and fuzzy company name.

    If accounts_df is None, auto-generate account groupings from the leads.
    """
    leads = leads_df.copy()
    leads["account_id"] = None
    leads["account_match_method"] = None
    leads["account_match_score"] = None

    if accounts_df is not None:
        # Match against provided accounts
        for idx, row in leads.iterrows():
            domain = row.get(domain_field)
            company = row.get(company_field)

            # Domain exact match
            if pd.notna(domain) and domain_field in accounts_df.columns:
                matches = accounts_df[accounts_df[domain_field] == domain]
                if len(matches) > 0:
                    leads.at[idx, "account_id"] = str(matches.index[0])
                    leads.at[idx, "account_match_method"] = "domain_exact"
                    leads.at[idx, "account_match_score"] = 100.0
                    continue

            # Fuzzy company match
            if pd.notna(company) and company_field in accounts_df.columns:
                best_score = 0
                best_idx = None
                for aidx, arow in accounts_df.iterrows():
                    acompany = arow.get(company_field)
                    if pd.notna(acompany):
                        score = fuzz.token_sort_ratio(str(company), str(acompany))
                        if score > best_score and score >= threshold:
                            best_score = score
                            best_idx = aidx

                if best_idx is not None:
                    leads.at[idx, "account_id"] = str(best_idx)
                    leads.at[idx, "account_match_method"] = "company_fuzzy"
                    leads.at[idx, "account_match_score"] = float(best_score)
    else:
        # Auto-generate accounts from leads by grouping on domain
        account_map = {}
        account_counter = 0

        for idx, row in leads.iterrows():
            domain = row.get(domain_field)
            company = row.get(company_field)

            key = str(domain).lower() if pd.notna(domain) else None

            if key and key in account_map:
                leads.at[idx, "account_id"] = account_map[key]
                leads.at[idx, "account_match_method"] = "domain_group"
                leads.at[idx, "account_match_score"] = 100.0
            elif key:
                account_counter += 1
                acct_id = f"ACCT-{account_counter:04d}"
                account_map[key] = acct_id
                leads.at[idx, "account_id"] = acct_id
                leads.at[idx, "account_match_method"] = "domain_group"
                leads.at[idx, "account_match_score"] = 100.0

    return leads


def cross_object_dedupe(
    df: pd.DataFrame,
    match_fields: list[str],
    threshold: int = 85,
) -> list[dict]:
    """Find potential duplicate records across different object types or sources."""
    pairs = []
    seen = set()

    source_col = None
    for col in df.columns:
        if col.lower() in ("source", "data_source", "object_type", "record_type"):
            source_col = col
            break

    for i in range(len(df)):
        for j in range(i + 1, min(i + 100, len(df))):  # Limit comparisons
            pair_key = (i, j)
            if pair_key in seen:
                continue

            scores = []
            for field in match_fields:
                if field not in df.columns:
                    continue
                val_a = str(df.iloc[i][field]) if pd.notna(df.iloc[i][field]) else ""
                val_b = str(df.iloc[j][field]) if pd.notna(df.iloc[j][field]) else ""
                if val_a and val_b:
                    scores.append(fuzz.token_sort_ratio(val_a, val_b))

            if scores:
                avg = sum(scores) / len(scores)
                if avg >= threshold:
                    seen.add(pair_key)
                    pair_info = {
                        "record_a": i,
                        "record_b": j,
                        "similarity": round(avg, 2),
                    }
                    if source_col:
                        pair_info["source_a"] = df.iloc[i].get(source_col)
                        pair_info["source_b"] = df.iloc[j].get(source_col)
                    pairs.append(pair_info)

    return pairs


def deduplicate(df: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, dict]:
    """Run the full deduplication pipeline. Returns cleaned df and stats."""
    dedup_cfg = config.get("deduplication", {})
    blocking_keys = dedup_cfg.get("blocking_keys", ["email_normalized"])
    exact_fields = dedup_cfg.get("exact_match_fields", ["email_normalized"])
    fuzzy_cfg = dedup_cfg.get("fuzzy", {})
    strategy = dedup_cfg.get("survivorship", {}).get("strategy", "most_complete")

    stats = {
        "records_before": len(df),
        "exact_duplicate_clusters": 0,
        "fuzzy_duplicate_pairs": 0,
        "records_merged": 0,
    }

    # Phase 1: Exact dedup
    exact_clusters = find_exact_duplicates(df, exact_fields)
    stats["exact_duplicate_clusters"] = len(exact_clusters)

    # Phase 2: Fuzzy dedup within blocks
    fuzzy_pairs = []
    if fuzzy_cfg.get("enabled", True):
        blocks = build_blocks(df, blocking_keys)
        fuzzy_fields = fuzzy_cfg.get("fields", ["company_name_clean"])
        threshold = fuzzy_cfg.get("threshold", 85)
        algorithm = fuzzy_cfg.get("algorithm", "token_sort_ratio")

        fuzzy_pairs = find_fuzzy_duplicates(df, blocks, fuzzy_fields, threshold, algorithm)
        stats["fuzzy_duplicate_pairs"] = len(fuzzy_pairs)

        # Convert fuzzy pairs to clusters
        for pair in fuzzy_pairs:
            exact_clusters.append({pair["record_a"], pair["record_b"]})

    # Merge
    records_before = len(df)
    df = merge_duplicates(df, exact_clusters, strategy)
    stats["records_merged"] = records_before - len(df)
    stats["records_after"] = len(df)

    return df, stats
