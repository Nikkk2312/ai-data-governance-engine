"""Dynamic re-scoring — scores update in real-time as data changes."""

from __future__ import annotations

from datetime import datetime

import pandas as pd


class ScoringProfile:
    """A named scoring profile with configurable weights."""

    def __init__(self, name: str, description: str = ""):
        self.name = name
        self.description = description
        self.criteria: list[dict] = []
        self.created_at = datetime.now().isoformat()
        self.last_run: str | None = None
        self.run_count = 0

    def add_criterion(self, field: str, weight: float, scoring_type: str = "linear",
                      params: dict = None):
        """Add a scoring criterion.

        scoring_type: linear, threshold, categorical, completeness, recency
        """
        self.criteria.append({
            "field": field,
            "weight": weight,
            "scoring_type": scoring_type,
            "params": params or {},
        })

    def score(self, df: pd.DataFrame) -> pd.Series:
        """Score all records using this profile."""
        scores = pd.Series(0.0, index=df.index)
        total_weight = sum(c["weight"] for c in self.criteria)

        for criterion in self.criteria:
            field = criterion["field"]
            weight = criterion["weight"]
            scoring_type = criterion["scoring_type"]
            params = criterion["params"]

            # Find matching column
            col = self._find_col(df, field)
            if not col:
                continue

            field_score = self._score_field(df[col], scoring_type, params)
            scores += field_score * (weight / total_weight) if total_weight > 0 else 0

        self.last_run = datetime.now().isoformat()
        self.run_count += 1
        return (scores * 100).clip(0, 100).round(1)

    def _score_field(self, series: pd.Series, scoring_type: str, params: dict) -> pd.Series:
        """Score a single field."""
        if scoring_type == "linear":
            # Normalize numeric values to 0-1
            numeric = pd.to_numeric(series, errors="coerce")
            if numeric.max() > numeric.min():
                return (numeric - numeric.min()) / (numeric.max() - numeric.min())
            return pd.Series(0.5, index=series.index)

        elif scoring_type == "threshold":
            # Binary: above threshold = 1, below = 0
            threshold = params.get("threshold", 50)
            numeric = pd.to_numeric(series, errors="coerce").fillna(0)
            return (numeric >= threshold).astype(float)

        elif scoring_type == "categorical":
            # Map specific values to scores
            value_scores = params.get("values", {})
            return series.apply(
                lambda x: value_scores.get(str(x).lower().strip(), 0) if pd.notna(x) else 0
            ).fillna(0)

        elif scoring_type == "completeness":
            # 1 if field is populated, 0 if empty
            return series.apply(
                lambda x: 1.0 if pd.notna(x) and str(x).strip() != "" else 0.0
            )

        elif scoring_type == "inverse":
            # Lower values score higher (e.g., days since last activity)
            numeric = pd.to_numeric(series, errors="coerce")
            if numeric.max() > numeric.min():
                return 1 - (numeric - numeric.min()) / (numeric.max() - numeric.min())
            return pd.Series(0.5, index=series.index)

        return pd.Series(0.0, index=series.index)

    def _find_col(self, df: pd.DataFrame, field: str) -> str | None:
        if field in df.columns:
            return field
        for col in df.columns:
            if field in col.lower():
                return col
        return None

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "criteria_count": len(self.criteria),
            "criteria": self.criteria,
            "created_at": self.created_at,
            "last_run": self.last_run,
            "run_count": self.run_count,
        }


class DynamicScoringEngine:
    """Manages multiple scoring profiles and real-time rescoring."""

    def __init__(self):
        self.profiles: dict[str, ScoringProfile] = {}
        self._load_defaults()

    def _load_defaults(self):
        """Load default scoring profiles."""
        # ICP fit profile
        p = ScoringProfile("icp_fit", "Ideal Customer Profile fit scoring")
        p.add_criterion("employee", 0.25, "linear")
        p.add_criterion("revenue", 0.20, "linear")
        p.add_criterion("industry", 0.20, "categorical",
                       {"values": {"technology": 1.0, "saas": 1.0, "finance": 0.8,
                                  "healthcare": 0.7, "manufacturing": 0.5}})
        p.add_criterion("title", 0.20, "categorical",
                       {"values": {"ceo": 1.0, "cto": 1.0, "vp": 0.9, "director": 0.8,
                                  "manager": 0.6, "analyst": 0.3}})
        p.add_criterion("email", 0.15, "completeness")
        self.profiles["icp_fit"] = p

        # Engagement profile
        p = ScoringProfile("engagement", "Engagement-based scoring")
        p.add_criterion("score", 0.40, "linear")
        p.add_criterion("email", 0.20, "completeness")
        p.add_criterion("phone", 0.20, "completeness")
        p.add_criterion("linkedin", 0.20, "completeness")
        self.profiles["engagement"] = p

        # Data quality profile
        p = ScoringProfile("data_quality", "Data completeness scoring")
        p.add_criterion("email", 0.25, "completeness")
        p.add_criterion("phone", 0.15, "completeness")
        p.add_criterion("company", 0.20, "completeness")
        p.add_criterion("title", 0.15, "completeness")
        p.add_criterion("country", 0.10, "completeness")
        p.add_criterion("industry", 0.15, "completeness")
        self.profiles["data_quality"] = p

    def create_profile(self, name: str, description: str = "",
                       criteria: list[dict] = None) -> ScoringProfile:
        """Create a new scoring profile."""
        p = ScoringProfile(name, description)
        if criteria:
            for c in criteria:
                p.add_criterion(
                    c.get("field", ""),
                    c.get("weight", 1.0),
                    c.get("scoring_type", "linear"),
                    c.get("params"),
                )
        self.profiles[name] = p
        return p

    def score_with_profile(self, df: pd.DataFrame, profile_name: str) -> pd.DataFrame:
        """Score a DataFrame using a specific profile."""
        df = df.copy()

        profile = self.profiles.get(profile_name)
        if not profile:
            df[f"{profile_name}_score"] = 50.0
            return df

        scores = profile.score(df)
        df[f"{profile_name}_score"] = scores

        return df

    def score_all_profiles(self, df: pd.DataFrame) -> pd.DataFrame:
        """Score with ALL profiles simultaneously."""
        df = df.copy()

        for name, profile in self.profiles.items():
            scores = profile.score(df)
            df[f"{name}_score"] = scores

        # Composite score = average of all profiles
        score_cols = [f"{name}_score" for name in self.profiles.keys() if f"{name}_score" in df.columns]
        if score_cols:
            df["composite_dynamic_score"] = df[score_cols].mean(axis=1).round(1)

        return df

    def list_profiles(self) -> list[dict]:
        return [p.to_dict() for p in self.profiles.values()]

    def get_stats(self) -> dict:
        return {
            "total_profiles": len(self.profiles),
            "total_runs": sum(p.run_count for p in self.profiles.values()),
            "profiles": {name: p.run_count for name, p in self.profiles.items()},
        }
