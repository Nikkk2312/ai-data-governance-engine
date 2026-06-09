"""Lookalike scoring — find companies/contacts similar to your best customers."""

from __future__ import annotations

import pandas as pd
import numpy as np


def compute_similarity_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract numeric features for similarity computation."""
    features = pd.DataFrame(index=df.index)

    # Industry encoding (one-hot for top industries)
    if "industry" in df.columns:
        top_industries = df["industry"].value_counts().head(10).index
        for ind in top_industries:
            features[f"industry_{ind}"] = (df["industry"] == ind).astype(int)

    # Company size buckets
    emp_col = None
    for col in df.columns:
        if "employee" in col.lower():
            emp_col = col
            break
    if emp_col:
        try:
            emp = pd.to_numeric(df[emp_col], errors="coerce").fillna(0)
            features["size_small"] = ((emp > 0) & (emp <= 50)).astype(int)
            features["size_mid"] = ((emp > 50) & (emp <= 500)).astype(int)
            features["size_large"] = ((emp > 500) & (emp <= 5000)).astype(int)
            features["size_enterprise"] = (emp > 5000).astype(int)
        except (ValueError, TypeError):
            pass

    # Country encoding
    if "country" in df.columns:
        top_countries = df["country"].value_counts().head(5).index
        for country in top_countries:
            features[f"country_{country}"] = (df["country"] == country).astype(int)

    # Seniority signals from title
    title_col = None
    for col in df.columns:
        if "title" in col.lower():
            title_col = col
            break
    if title_col:
        titles = df[title_col].fillna("").str.lower()
        features["is_executive"] = titles.str.contains(r"c[eotiofs]o|chief|president|founder", regex=True).astype(int)
        features["is_vp"] = titles.str.contains(r"vp|vice president|svp", regex=True).astype(int)
        features["is_director"] = titles.str.contains(r"director|head of", regex=True).astype(int)

    # Data quality signals
    if "deliverability_score" in df.columns:
        features["good_email"] = (pd.to_numeric(df["deliverability_score"], errors="coerce") > 0.7).astype(int)

    return features


def find_lookalikes(df: pd.DataFrame, seed_indices: list[int] = None,
                    seed_filter: dict = None, top_n: int = 20) -> pd.DataFrame:
    """Find records most similar to a seed set (your best customers).

    Args:
        df: Full DataFrame
        seed_indices: Indices of seed records (best customers)
        seed_filter: Dict of {column: value} to select seeds (e.g., {"icp_tier": "A"})
        top_n: Number of lookalikes to return

    Returns:
        DataFrame sorted by similarity score (highest = most similar to seeds)
    """
    df = df.copy()

    # Determine seeds
    if seed_filter:
        seed_mask = pd.Series(True, index=df.index)
        for col, val in seed_filter.items():
            if col in df.columns:
                seed_mask &= df[col].astype(str) == str(val)
        seed_indices = df[seed_mask].index.tolist()
    elif seed_indices is None:
        # Default: use top-scored records as seeds
        score_col = None
        for col in df.columns:
            if "score" in col.lower() and "icp" in col.lower():
                score_col = col
                break
        if not score_col:
            for col in df.columns:
                if "score" in col.lower():
                    score_col = col
                    break
        if score_col:
            seed_indices = df.nlargest(max(5, len(df) // 10), score_col).index.tolist()
        else:
            seed_indices = df.head(5).index.tolist()

    if not seed_indices:
        df["lookalike_score"] = 0.0
        return df.head(top_n)

    # Extract features
    features = compute_similarity_features(df)
    if features.empty or len(features.columns) == 0:
        df["lookalike_score"] = 0.0
        return df.head(top_n)

    # Compute seed centroid (average feature vector of seeds)
    seed_features = features.loc[seed_indices]
    centroid = seed_features.mean()

    # Compute cosine similarity to centroid
    def cosine_sim(row):
        dot = (row * centroid).sum()
        norm_row = np.sqrt((row ** 2).sum())
        norm_centroid = np.sqrt((centroid ** 2).sum())
        if norm_row == 0 or norm_centroid == 0:
            return 0.0
        return float(dot / (norm_row * norm_centroid))

    similarities = features.apply(cosine_sim, axis=1)
    df["lookalike_score"] = (similarities * 100).round(1)

    # Exclude seeds from results
    non_seed = df[~df.index.isin(seed_indices)]

    return non_seed.nlargest(top_n, "lookalike_score")


def segment_by_similarity(df: pd.DataFrame, seed_filter: dict = None) -> dict:
    """Segment the entire dataset by similarity to seeds."""
    lookalikes = find_lookalikes(df, seed_filter=seed_filter, top_n=len(df))

    tiers = {
        "highly_similar": len(lookalikes[lookalikes["lookalike_score"] >= 80]),
        "moderately_similar": len(lookalikes[(lookalikes["lookalike_score"] >= 50) & (lookalikes["lookalike_score"] < 80)]),
        "low_similarity": len(lookalikes[(lookalikes["lookalike_score"] >= 20) & (lookalikes["lookalike_score"] < 50)]),
        "dissimilar": len(lookalikes[lookalikes["lookalike_score"] < 20]),
    }

    return {
        "seed_filter": seed_filter,
        "total_scored": len(lookalikes),
        "avg_similarity": round(float(lookalikes["lookalike_score"].mean()), 1),
        "tiers": tiers,
    }
