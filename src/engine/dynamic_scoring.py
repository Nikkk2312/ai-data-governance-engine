"""Scoring profiles that are recomputed on request as the data changes.

A profile is a weighted list of criteria. Each criterion turns one column into
a value from 0 to 1. A missing or unreadable cell scores 0 for that criterion
and never turns the whole row into NaN. A criterion whose column is not in the
data is skipped and listed in ``ScoringProfile.last_skipped``.
"""

from __future__ import annotations

import math
import re
from datetime import datetime

import pandas as pd

from engine import columns as cols
from engine.title_standardization import CLEVEL_MAP, has_keyword

# Short field names used by the default profiles, and the column names they may point at.
_ALIASES = {
    "employee": ("employees", "employee_count", "employeecount", "num_employees",
                 "number_of_employees", "no_of_employees", "headcount", "company_size"),
    "revenue": ("revenue", "annual_revenue", "annualrevenue", "arr"),
    "industry": ("industry", "sector", "vertical"),
    "linkedin": ("linkedin", "linkedin_url", "linkedin_profile", "linkedin_profile_url"),
    "score": ("score", "lead_score"),
}
_ALIASES["employees"] = _ALIASES["employee"]

# "chief executive officer" -> "ceo", longest names first
_LONG_TO_SHORT = sorted(((full.lower(), short) for short, full in CLEVEL_MAP.items()),
                        key=lambda pair: -len(pair[0]))


def _key(name) -> str:
    return str(name).strip().lower().replace(" ", "_").replace("-", "_")


def _to_number(value) -> float:
    """Read a number from a cell. "1,200", "$5,000" and "51-200" (midpoint) are understood."""
    if not cols.is_filled(value) or isinstance(value, bool):
        return float("nan")
    if isinstance(value, (int, float)):
        return float(value)
    raw = str(value).replace(",", "").replace("$", "").strip().rstrip("+")
    try:
        number = float(raw)
        return number if math.isfinite(number) else float("nan")
    except ValueError:
        pass
    band = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(?:-|to)\s*(\d+(?:\.\d+)?)", raw)
    if band:
        return (float(band.group(1)) + float(band.group(2))) / 2
    return float("nan")


def _category_score(value, value_scores: dict) -> float:
    """Score of a text cell against a keyword table.

    An exact match wins. Otherwise every key that appears in the cell as a
    whole word counts and the best one is used, so "VP of Sales" matches "vp"
    and "Chief Executive Officer" matches "ceo", while "Coordinator" does not
    match "coo".
    """
    if not cols.is_filled(value):
        return 0.0
    cell = re.sub(r"\s+", " ", str(value).lower().strip())
    if cell in value_scores:
        return float(value_scores[cell])
    short = cell.replace("vice president", "vp")
    for full, abbreviation in _LONG_TO_SHORT:
        short = short.replace(full, abbreviation)
    hits = [float(score) for key, score in value_scores.items() if has_keyword(short, [str(key)])]
    return max(hits) if hits else 0.0


class ScoringProfile:
    """A named scoring profile with configurable weights."""

    def __init__(self, name: str, description: str = ""):
        self.name = name
        self.description = description
        self.criteria: list[dict] = []
        self.created_at = datetime.now().isoformat()
        self.last_run: str | None = None
        self.run_count = 0
        self.last_skipped: list[str] = []

    def add_criterion(self, field: str, weight: float, scoring_type: str = "linear",
                      params: dict = None):
        """Add a scoring criterion.

        scoring_type: linear, inverse, threshold, categorical, completeness

        linear and inverse take optional params "min" and "max" (a fixed
        scale, so a record scores the same whatever else is in the batch) and
        "scale": "log". Without them the scale is the lowest and highest value
        of the batch being scored.
        """
        self.criteria.append({
            "field": field,
            "weight": weight,
            "scoring_type": scoring_type,
            "params": params or {},
        })

    def score(self, df: pd.DataFrame) -> pd.Series:
        """Score all records using this profile (0 to 100, never NaN)."""
        scores = pd.Series(0.0, index=df.index)
        total_weight = sum(c["weight"] for c in self.criteria)
        skipped = []

        for criterion in self.criteria:
            field = criterion["field"]
            weight = criterion["weight"]
            scoring_type = criterion["scoring_type"]
            params = criterion["params"]

            # Find matching column
            col = self._find_col(df, field)
            if not col:
                skipped.append(field)
                continue

            field_score = self._score_field(df[col], scoring_type, params).fillna(0.0)
            if total_weight > 0:
                scores += field_score.astype(float) * (weight / total_weight)

        self.last_skipped = skipped
        self.last_run = datetime.now().isoformat()
        self.run_count += 1
        return (scores * 100).clip(0, 100).round(1)

    def _scaled(self, series: pd.Series, params: dict) -> pd.Series:
        """Numbers of a column placed on a 0 to 1 scale. Unreadable cells score 0."""
        numeric = series.map(_to_number).astype(float)
        low, high = params.get("min"), params.get("max")
        low = float(numeric.min()) if low is None else float(low)
        high = float(numeric.max()) if high is None else float(high)

        if params.get("scale") == "log":
            numeric = numeric.where(numeric > 0).map(lambda v: math.log10(v) if v == v else v)
            low = math.log10(low) if low > 0 else 0.0
            high = math.log10(high) if high > 0 else 0.0

        if high > low:
            scaled = ((numeric - low) / (high - low)).clip(0, 1)
        else:
            # Every value is the same and no scale was given: nothing to rank by.
            scaled = pd.Series(0.5, index=series.index).where(numeric.notna())
        return scaled

    def _score_field(self, series: pd.Series, scoring_type: str, params: dict) -> pd.Series:
        """Score a single field. Always returns values from 0 to 1 with no NaN."""
        if scoring_type == "linear":
            return self._scaled(series, params).fillna(0.0)

        elif scoring_type == "threshold":
            # Binary: above threshold = 1, below = 0
            threshold = _to_number(params.get("threshold", 50))
            numeric = series.map(_to_number).astype(float)
            return (numeric >= threshold).fillna(False).astype(float)

        elif scoring_type == "categorical":
            # Map specific values to scores
            value_scores = {str(k).lower().strip(): v for k, v in params.get("values", {}).items()}
            return series.map(lambda x: _category_score(x, value_scores)).astype(float)

        elif scoring_type == "completeness":
            # 1 if field is populated, 0 if empty
            return series.map(lambda x: 1.0 if cols.is_filled(x) else 0.0).astype(float)

        elif scoring_type == "inverse":
            # Lower values score higher (e.g., days since last activity)
            scaled = self._scaled(series, params)
            return (1 - scaled).where(scaled.notna(), 0.0)

        return pd.Series(0.0, index=series.index)

    def _find_col(self, df: pd.DataFrame, field: str) -> str | None:
        """Resolve a criterion field to a data column.

        An exact name wins (case and spaces ignored). Known short names
        ("email", "phone", "company", "title", "country", "employee",
        "revenue", "industry", "linkedin", "score") go to the raw data column.
        There is no loose substring search, so "score" never picks up
        "icp_fit_score" and "email" never picks up "email_category".
        """
        own_output = f"{self.name}_score"
        if field in df.columns and field != own_output:
            return field
        wanted = _key(field)
        if not wanted:
            return None
        # A profile never reads the score column it writes itself.
        by_key = {_key(c): c for c in reversed(list(df.columns)) if c != own_output}
        if wanted in by_key:
            return by_key[wanted]

        if wanted == "email":
            found = cols.email_columns(df)
        elif wanted == "phone":
            found = cols.phone_columns(df)
        elif wanted == "company":
            found = cols.company_columns(df)
        elif wanted == "title":
            title = cols.title_column(df)
            found = [title] if title else []
        elif wanted == "country":
            found = cols.country_columns(df)
        else:
            found = [by_key[name] for name in _ALIASES.get(wanted, ()) if name in by_key]
        return found[0] if found else None

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "criteria_count": len(self.criteria),
            "criteria": self.criteria,
            "created_at": self.created_at,
            "last_run": self.last_run,
            "run_count": self.run_count,
            "last_skipped": self.last_skipped,
        }


class DynamicScoringEngine:
    """Manages multiple scoring profiles. Scores are recomputed each time they are asked for."""

    def __init__(self):
        self.profiles: dict[str, ScoringProfile] = {}
        self._load_defaults()

    def _load_defaults(self):
        """Load default scoring profiles."""
        # ICP fit profile. Size and revenue use fixed log scales, so a record
        # scores the same alone or inside a batch.
        p = ScoringProfile("icp_fit", "Ideal Customer Profile fit scoring")
        p.add_criterion("employee", 0.25, "linear", {"min": 1, "max": 10000, "scale": "log"})
        p.add_criterion("revenue", 0.20, "linear", {"min": 100000, "max": 1000000000, "scale": "log"})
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
        p.add_criterion("score", 0.40, "linear", {"min": 0, "max": 100})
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
        """Score a DataFrame using a specific profile.

        An unknown profile name adds no column. The reason is stored in
        ``df.attrs["scoring_error"]`` on the returned frame.
        """
        df = df.copy()

        profile = self.profiles.get(profile_name)
        if not profile:
            known = ", ".join(sorted(self.profiles))
            df.attrs["scoring_error"] = f"Unknown scoring profile '{profile_name}'. Known profiles: {known}"
            return df
        df.attrs.pop("scoring_error", None)

        scores = profile.score(df)
        df[f"{profile_name}_score"] = scores

        return df

    def score_all_profiles(self, df: pd.DataFrame) -> pd.DataFrame:
        """Score with every profile. Each profile reads the input data only."""
        source = df
        df = df.copy()
        df.attrs.pop("scoring_error", None)

        for name, profile in self.profiles.items():
            # Score against the frame as it came in, so one profile never
            # reads a score column another profile has just added.
            df[f"{name}_score"] = profile.score(source)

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
