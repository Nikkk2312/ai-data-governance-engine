"""Configurable match thresholds per field — fine-grained dedup control."""

from __future__ import annotations

from datetime import datetime

import pandas as pd
from rapidfuzz import fuzz


class FieldMatchConfig:
    """Match configuration for a single field."""

    def __init__(self, field: str, match_type: str = "fuzzy", threshold: float = 80,
                 weight: float = 1.0, required: bool = False):
        self.field = field
        self.match_type = match_type  # exact, fuzzy, phonetic, prefix, domain, numeric_range
        self.threshold = threshold
        self.weight = weight
        self.required = required  # If True, match must pass for overall match

    def compare(self, val_a: str, val_b: str) -> float:
        """Compare two values and return a similarity score (0-100)."""
        if not val_a or not val_b:
            return 0.0

        val_a = str(val_a).lower().strip()
        val_b = str(val_b).lower().strip()

        if self.match_type == "exact":
            return 100.0 if val_a == val_b else 0.0

        elif self.match_type == "fuzzy":
            return float(fuzz.ratio(val_a, val_b))

        elif self.match_type == "token_sort":
            return float(fuzz.token_sort_ratio(val_a, val_b))

        elif self.match_type == "token_set":
            return float(fuzz.token_set_ratio(val_a, val_b))

        elif self.match_type == "partial":
            return float(fuzz.partial_ratio(val_a, val_b))

        elif self.match_type == "prefix":
            # Match on first N characters
            n = 5
            return 100.0 if val_a[:n] == val_b[:n] else 0.0

        elif self.match_type == "domain":
            # Extract and compare email domains
            domain_a = val_a.split("@")[-1] if "@" in val_a else val_a
            domain_b = val_b.split("@")[-1] if "@" in val_b else val_b
            return 100.0 if domain_a == domain_b else 0.0

        elif self.match_type == "numeric_range":
            # Compare numeric values within a range
            try:
                num_a = float(val_a.replace(",", ""))
                num_b = float(val_b.replace(",", ""))
                if num_a == 0 and num_b == 0:
                    return 100.0
                diff_pct = abs(num_a - num_b) / max(abs(num_a), abs(num_b))
                return max(0, (1 - diff_pct) * 100)
            except (ValueError, ZeroDivisionError):
                return 0.0

        return 0.0

    def is_match(self, val_a: str, val_b: str) -> bool:
        """Check if two values are a match based on threshold."""
        return self.compare(val_a, val_b) >= self.threshold

    def to_dict(self) -> dict:
        return {
            "field": self.field,
            "match_type": self.match_type,
            "threshold": self.threshold,
            "weight": self.weight,
            "required": self.required,
        }


class MatchProfile:
    """A complete matching profile with per-field configurations."""

    def __init__(self, name: str, description: str = ""):
        self.name = name
        self.description = description
        self.field_configs: list[FieldMatchConfig] = []
        self.overall_threshold: float = 70.0
        self.created_at = datetime.now().isoformat()

    def add_field(self, field: str, match_type: str = "fuzzy",
                  threshold: float = 80, weight: float = 1.0, required: bool = False):
        """Add a field matching configuration."""
        self.field_configs.append(FieldMatchConfig(field, match_type, threshold, weight, required))

    def compare_records(self, record_a: dict, record_b: dict) -> dict:
        """Compare two records using all field configurations."""
        field_scores = {}
        total_weight = 0
        weighted_score = 0
        required_pass = True

        for config in self.field_configs:
            val_a = self._get_field(record_a, config.field)
            val_b = self._get_field(record_b, config.field)

            if not val_a or not val_b:
                field_scores[config.field] = {"score": 0, "skipped": True}
                continue

            score = config.compare(val_a, val_b)
            field_scores[config.field] = {
                "score": round(score, 1),
                "match_type": config.match_type,
                "threshold": config.threshold,
                "passes": score >= config.threshold,
            }

            weighted_score += score * config.weight
            total_weight += config.weight

            if config.required and score < config.threshold:
                required_pass = False

        overall_score = weighted_score / total_weight if total_weight > 0 else 0
        is_match = overall_score >= self.overall_threshold and required_pass

        return {
            "overall_score": round(overall_score, 1),
            "is_match": is_match,
            "required_fields_pass": required_pass,
            "field_scores": field_scores,
        }

    def find_matches(self, df: pd.DataFrame) -> list[dict]:
        """Find all matching pairs in a DataFrame."""
        matches = []
        n = len(df)

        for i in range(min(n, 500)):  # Cap at 500 for performance
            for j in range(i + 1, min(n, 500)):
                record_a = df.iloc[i].to_dict()
                record_b = df.iloc[j].to_dict()

                result = self.compare_records(record_a, record_b)
                if result["is_match"]:
                    matches.append({
                        "index_a": int(df.index[i]),
                        "index_b": int(df.index[j]),
                        "overall_score": result["overall_score"],
                        "field_scores": result["field_scores"],
                    })

        matches.sort(key=lambda x: -x["overall_score"])
        return matches

    def _get_field(self, record: dict, field: str) -> str | None:
        """Get field value, trying exact and partial matches."""
        if field in record:
            val = record[field]
            return str(val).strip() if pd.notna(val) and str(val).strip() else None
        for key in record:
            if field in key.lower():
                val = record[key]
                return str(val).strip() if pd.notna(val) and str(val).strip() else None
        return None

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "overall_threshold": self.overall_threshold,
            "field_configs": [c.to_dict() for c in self.field_configs],
            "created_at": self.created_at,
        }


class MatchConfigManager:
    """Manages multiple match profiles."""

    def __init__(self):
        self.profiles: dict[str, MatchProfile] = {}
        self._load_defaults()

    def _load_defaults(self):
        """Load default match profiles."""
        # Strict profile (for high-confidence dedup)
        p = MatchProfile("strict", "High-confidence matching — fewer false positives")
        p.add_field("email", "exact", 100, 3.0, required=True)
        p.overall_threshold = 90
        self.profiles["strict"] = p

        # Standard profile
        p = MatchProfile("standard", "Balanced matching for general dedup")
        p.add_field("email", "exact", 100, 2.0)
        p.add_field("name", "fuzzy", 85, 1.5)
        p.add_field("company", "token_sort", 80, 1.0)
        p.add_field("phone", "exact", 100, 1.5)
        p.overall_threshold = 70
        self.profiles["standard"] = p

        # Loose profile (catch more potential duplicates)
        p = MatchProfile("loose", "Aggressive matching — more candidates for review")
        p.add_field("email", "domain", 100, 1.0)
        p.add_field("name", "fuzzy", 70, 2.0)
        p.add_field("company", "token_set", 70, 1.0)
        p.add_field("title", "partial", 60, 0.5)
        p.overall_threshold = 55
        self.profiles["loose"] = p

    def create_profile(self, name: str, description: str = "",
                       fields: list[dict] = None, threshold: float = 70) -> MatchProfile:
        """Create a new match profile."""
        p = MatchProfile(name, description)
        p.overall_threshold = threshold
        if fields:
            for f in fields:
                p.add_field(
                    f.get("field", ""),
                    f.get("match_type", "fuzzy"),
                    f.get("threshold", 80),
                    f.get("weight", 1.0),
                    f.get("required", False),
                )
        self.profiles[name] = p
        return p

    def run_profile(self, df: pd.DataFrame, profile_name: str = "standard") -> list[dict]:
        """Run a match profile against a DataFrame."""
        profile = self.profiles.get(profile_name)
        if not profile:
            return []
        return profile.find_matches(df)

    def list_profiles(self) -> list[dict]:
        return [p.to_dict() for p in self.profiles.values()]

    def get_profile(self, name: str) -> dict | None:
        p = self.profiles.get(name)
        return p.to_dict() if p else None
