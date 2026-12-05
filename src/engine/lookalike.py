"""Lookalike scoring: find companies and contacts similar to a chosen seed set.

Each record becomes a short vector of 0/1 features (industry, size bucket,
country, seniority, email quality). The score is the cosine similarity between
a record and the average seed vector, on a 0 to 100 scale.
"""

from __future__ import annotations

import re

import pandas as pd
import numpy as np

from engine.columns import country_columns, is_derived, is_filled, seniority_key, text, title_column
from engine.title_standardization import classify_title


def _key(value) -> str:
    """A value as text for comparison: lower case, "5.0" reads as "5", missing reads as ""."""
    if not is_filled(value):
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return text(value).lower()


def _tier_key(value) -> str:
    """Like ``_key``, with a leading "tier" dropped, so "A" and "Tier A" compare equal."""
    return re.sub(r"^tier[\s_\-]*", "", _key(value))


def _named(df: pd.DataFrame, name: str):
    """The column with this exact name, in any case."""
    for col in df.columns:
        if str(col).lower() == name:
            return col
    return None


def compute_similarity_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract numeric features for similarity computation."""
    features = pd.DataFrame(index=df.index)

    # Industry encoding (one-hot for top industries)
    industry_col = _named(df, "industry")
    if industry_col is not None:
        industries = df[industry_col].map(_key)
        for ind in industries[industries != ""].value_counts().head(10).index:
            features[f"industry_{ind}"] = (industries == ind).astype(int)

    # Company size buckets
    emp_col = None
    for col in df.columns:
        if "employee" in str(col).lower() and not is_derived(col):
            emp_col = col
            break
    if emp_col is not None:
        emp = pd.to_numeric(df[emp_col], errors="coerce").fillna(0)
        features["size_small"] = ((emp > 0) & (emp <= 50)).astype(int)
        features["size_mid"] = ((emp > 50) & (emp <= 500)).astype(int)
        features["size_large"] = ((emp > 500) & (emp <= 5000)).astype(int)
        features["size_enterprise"] = (emp > 5000).astype(int)

    # Country encoding
    found = country_columns(df)
    if found:
        countries = df[found[0]].map(_key)
        for country in countries[countries != ""].value_counts().head(5).index:
            features[f"country_{country}"] = (countries == country).astype(int)

    # Seniority from the job title, read as whole words ("director" holds no "cto")
    title_col = title_column(df)
    if title_col is not None:
        levels = [seniority_key(classify_title(t)["seniority"]) if is_filled(t) else None
                  for t in df[title_col].tolist()]
        features["is_executive"] = pd.Series([int(l == "c_level") for l in levels], index=df.index)
        features["is_vp"] = pd.Series([int(l == "vp") for l in levels], index=df.index)
        features["is_director"] = pd.Series([int(l == "director") for l in levels], index=df.index)

    # Data quality signals
    if "deliverability_score" in df.columns:
        features["good_email"] = (pd.to_numeric(df["deliverability_score"], errors="coerce") > 0.7).astype(int)

    return features


def _seed_mask(df: pd.DataFrame, seed_filter: dict) -> tuple[np.ndarray, str | None]:
    """Rows picked by a seed filter, and an error when the filter cannot be applied.

    A filter with no entries, or one that names a column the data does not
    have, picks no rows.
    """
    nothing = np.zeros(len(df), dtype=bool)
    if not isinstance(seed_filter, dict) or not seed_filter:
        return nothing, "The seed filter is empty, so no seed records were picked."
    missing = [str(col) for col in seed_filter if col not in df.columns]
    if missing:
        return nothing, f"Seed filter column(s) not in the data: {', '.join(missing)}. No seed records were picked."

    mask = np.ones(len(df), dtype=bool)
    for col, wanted in seed_filter.items():
        options = wanted if isinstance(wanted, (list, tuple, set)) else [wanted]
        keys = {_tier_key(option) for option in options if is_filled(option)}
        mask &= np.array([is_filled(v) and _tier_key(v) in keys for v in df[col].tolist()], dtype=bool)
    if not mask.any():
        return mask, f"No record matches the seed filter {seed_filter}."
    return mask, None


def _default_seed_mask(df: pd.DataFrame) -> np.ndarray:
    """With no seeds given: the top-scored tenth of the records (at least 5), else the first 5."""
    mask = np.zeros(len(df), dtype=bool)
    by_name = {str(c).lower(): c for c in df.columns}
    score_col = next((by_name[n] for n in ("icp_score", "lead_score", "score") if n in by_name), None)
    if score_col is None:
        for col in df.columns:
            lower = str(col).lower()
            if ("score" in lower and not is_derived(col) and "lookalike" not in lower
                    and pd.api.types.is_numeric_dtype(df[col].dtype)):
                score_col = col
                break
    if score_col is not None:
        scores = pd.to_numeric(df[score_col], errors="coerce").to_numpy(dtype=float)
        order = [i for i in np.argsort(-np.nan_to_num(scores, nan=-np.inf), kind="stable") if not np.isnan(scores[i])]
        mask[order[:max(5, len(df) // 10)]] = True
    if not mask.any():
        mask[:5] = True
    return mask


def find_lookalikes(df: pd.DataFrame, seed_indices: list[int] = None,
                    seed_filter: dict = None, top_n: int = 20) -> pd.DataFrame:
    """Find records most similar to a seed set (your best customers).

    Args:
        df: Full DataFrame
        seed_indices: Index labels of seed records (best customers)
        seed_filter: Dict of {column: value} to select seeds, e.g. {"icp_tier": "A"}.
            "A" and "Tier A" both match a tier column. A list of values is allowed.
        top_n: Number of lookalikes to return

    Returns:
        DataFrame sorted by similarity score (highest = most similar to seeds).
        The seeds themselves are left out. When no seed record is found the
        result has no rows, and ``result.attrs["error"]`` says why.
    """
    df = df.copy()
    error = None

    # Determine seeds (as a True/False mask over the rows)
    if seed_filter is not None:
        seeds, error = _seed_mask(df, seed_filter)
    elif seed_indices is not None:
        seeds = np.asarray(df.index.isin(list(seed_indices)), dtype=bool)
        if not seeds.any():
            error = "None of the given seed indices are in the data."
    else:
        seeds = _default_seed_mask(df)

    try:
        top_n = max(int(top_n), 0)
    except (TypeError, ValueError):
        top_n = 20

    if not seeds.any():
        empty = df.iloc[0:0].copy()
        empty["lookalike_score"] = pd.Series(dtype=float)
        empty.attrs["error"] = error or "No seed records."
        empty.attrs["seed_count"] = 0
        return empty

    # Extract features
    features = compute_similarity_features(df)
    if features.empty or len(features.columns) == 0:
        empty = df.iloc[0:0].copy()
        empty["lookalike_score"] = pd.Series(dtype=float)
        empty.attrs["error"] = ("No usable feature columns (industry, employee count, country, title, "
                                "deliverability_score), so similarity cannot be computed.")
        empty.attrs["seed_count"] = int(seeds.sum())
        return empty

    # Cosine similarity of every row to the seed centroid (average seed vector)
    matrix = features.to_numpy(dtype=float)
    centroid = matrix[seeds].mean(axis=0)
    row_norms = np.sqrt((matrix ** 2).sum(axis=1))
    centroid_norm = np.sqrt((centroid ** 2).sum())
    with np.errstate(divide="ignore", invalid="ignore"):
        similarities = (matrix @ centroid) / (row_norms * centroid_norm)
    similarities = np.nan_to_num(similarities, nan=0.0, posinf=0.0, neginf=0.0)
    df["lookalike_score"] = np.round(similarities * 100, 1)

    # Exclude seeds from results
    non_seed = df[~seeds]
    order = np.argsort(-non_seed["lookalike_score"].to_numpy(), kind="stable")[:top_n]
    result = non_seed.iloc[order].copy()
    result.attrs["seed_count"] = int(seeds.sum())
    return result


def segment_by_similarity(df: pd.DataFrame, seed_filter: dict = None) -> dict:
    """Segment the entire dataset by similarity to seeds."""
    lookalikes = find_lookalikes(df, seed_filter=seed_filter, top_n=len(df))
    scores = lookalikes["lookalike_score"]

    tiers = {
        "highly_similar": int((scores >= 80).sum()),
        "moderately_similar": int(((scores >= 50) & (scores < 80)).sum()),
        "low_similarity": int(((scores >= 20) & (scores < 50)).sum()),
        "dissimilar": int((scores < 20).sum()),
    }

    result = {
        "seed_filter": seed_filter,
        "total_scored": len(lookalikes),
        "avg_similarity": round(float(scores.mean()), 1) if len(lookalikes) else None,
        "tiers": tiers,
        "seed_count": int(lookalikes.attrs.get("seed_count", 0)),
    }
    if lookalikes.attrs.get("error"):
        result["error"] = lookalikes.attrs["error"]
    return result
