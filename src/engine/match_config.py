"""Configurable match thresholds per field: fine-grained dedup control."""

from __future__ import annotations

import warnings
from datetime import datetime

import pandas as pd
from rapidfuzz import fuzz

from engine.columns import is_derived, is_filled, text

# Every row is compared with every other row, so the work grows with the
# square of the row count. Runs are limited to this many rows unless the
# caller asks for more. A run that leaves rows out says so.
DEFAULT_MAX_ROWS = 500

# Record keys tried, in order, for the common field names.
_FIELD_KEYS = {
    "email": ("email", "email_normalized", "email_address", "work_email", "business_email"),
    "company": ("company", "company_name", "organization", "organisation", "account", "account_name"),
    "phone": ("phone", "phone_e164", "phone_number", "mobile", "telephone"),
    "title": ("title", "job_title", "jobtitle", "position"),
}
_FULL_NAME_KEYS = ("name", "full_name", "fullname", "contact_name")
_FIRST_NAME_KEYS = ("first_name", "firstname", "first", "given_name")
_LAST_NAME_KEYS = ("last_name", "lastname", "last", "surname", "family_name")


def _index_label(idx):
    """An index label for a report: whole numbers stay numbers, anything else is kept as text."""
    if isinstance(idx, bool):
        return str(idx)
    try:
        if float(idx) == int(idx):
            return int(idx)
    except (TypeError, ValueError, OverflowError):
        pass
    return str(idx)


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
        self.last_run: dict = {}

    def add_field(self, field: str, match_type: str = "fuzzy",
                  threshold: float = 80, weight: float = 1.0, required: bool = False):
        """Add a field matching configuration."""
        self.field_configs.append(FieldMatchConfig(field, match_type, threshold, weight, required))

    def compare_records(self, record_a: dict, record_b: dict) -> dict:
        """Compare two records using all field configurations.

        Two records match when the weighted score reaches the overall
        threshold, every required field passes, and the fields that pass their
        own threshold carry at least half of the compared weight. The last
        rule stops one shared field (two colleagues at the same company) from
        outvoting a name that clearly differs.
        """
        field_scores = {}
        total_weight = 0
        weighted_score = 0
        passing_weight = 0
        required_pass = True

        for config in self.field_configs:
            val_a = self._get_field(record_a, config.field)
            val_b = self._get_field(record_b, config.field)

            if not val_a or not val_b:
                field_scores[config.field] = {"score": 0, "skipped": True}
                if config.required:
                    required_pass = False  # a required field that is missing cannot pass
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
            if score >= config.threshold:
                passing_weight += config.weight

            if config.required and score < config.threshold:
                required_pass = False

        overall_score = weighted_score / total_weight if total_weight > 0 else 0
        passing_share = passing_weight / total_weight if total_weight > 0 else 0
        is_match = bool(
            total_weight > 0
            and overall_score >= self.overall_threshold
            and required_pass
            and passing_share >= 0.5
        )

        return {
            "overall_score": round(overall_score, 1),
            "is_match": is_match,
            "required_fields_pass": required_pass,
            "field_scores": field_scores,
            "passing_weight_share": round(passing_share, 3),
        }

    def find_matches(self, df: pd.DataFrame, max_rows: int | None = DEFAULT_MAX_ROWS) -> list[dict]:
        """Find all matching pairs in a DataFrame.

        Only the first ``max_rows`` rows are compared (pass None for all rows).
        When rows are left out a warning is raised, and ``self.last_run`` says
        how many rows were compared out of how many.
        """
        matches = []
        n = len(df)
        limit = n if max_rows is None else min(n, max(int(max_rows), 0))

        self.last_run = {
            "rows_total": n,
            "rows_compared": limit,
            "truncated": limit < n,
        }
        if limit < n:
            self.last_run["note"] = (
                f"Only the first {limit} of {n} rows were compared. "
                "Rows after that were not checked for matches."
            )
            warnings.warn(self.last_run["note"], UserWarning, stacklevel=2)

        records = [df.iloc[i].to_dict() for i in range(limit)]
        for i in range(limit):
            for j in range(i + 1, limit):
                result = self.compare_records(records[i], records[j])
                if result["is_match"]:
                    matches.append({
                        "index_a": _index_label(df.index[i]),
                        "index_b": _index_label(df.index[j]),
                        "overall_score": result["overall_score"],
                        "field_scores": result["field_scores"],
                    })

        matches.sort(key=lambda x: -x["overall_score"])
        self.last_run["matches_found"] = len(matches)
        return matches

    def _get_field(self, record: dict, field: str) -> str | None:
        """Get a field value from a record.

        "name" means the person's whole name: a full-name key when there is
        one, otherwise first name plus last name. It is never just the first
        name, so two people who share a first name do not match on it.
        """
        def value_of(key) -> str | None:
            return text(record[key]) or None

        if field in record:
            return value_of(field)

        lowered = {str(k).lower(): k for k in record}
        wanted = str(field).lower()
        if wanted in lowered:
            return value_of(lowered[wanted])

        if wanted == "name":
            for key in _FULL_NAME_KEYS:
                if key in lowered and is_filled(record[lowered[key]]):
                    return value_of(lowered[key])
            first = next((text(record[lowered[k]]) for k in _FIRST_NAME_KEYS if k in lowered), "")
            last = next((text(record[lowered[k]]) for k in _LAST_NAME_KEYS if k in lowered), "")
            if first and last:
                return f"{first} {last}"
            # Half a name is not enough to compare people on
            return None

        for key in _FIELD_KEYS.get(wanted, ()):
            if key in lowered and is_filled(record[lowered[key]]):
                return value_of(lowered[key])

        # Last resort: a source column that has the field as a whole word ("work_phone")
        for key in record:
            words = str(key).lower().replace("-", "_").replace(" ", "_").split("_")
            if wanted in words and not is_derived(key):
                return value_of(key)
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
        self.last_run_info: dict = {}
        self._load_defaults()

    def _load_defaults(self):
        """Load default match profiles."""
        # Strict profile (for high-confidence dedup)
        p = MatchProfile("strict", "High-confidence matching: fewer false positives")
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
        p = MatchProfile("loose", "Aggressive matching: more candidates for review")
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

    def run_profile(self, df: pd.DataFrame, profile_name: str = "standard",
                    max_rows: int | None = DEFAULT_MAX_ROWS) -> list[dict]:
        """Run a match profile against a DataFrame.

        See ``MatchProfile.find_matches`` for the row limit. ``last_run_info``
        tells whether the last run left rows out.
        """
        profile = self.profiles.get(profile_name)
        if not profile:
            self.last_run_info = {"error": f"Unknown profile: {profile_name}"}
            return []
        matches = profile.find_matches(df, max_rows=max_rows)
        self.last_run_info = dict(profile.last_run, profile=profile_name)
        return matches

    def list_profiles(self) -> list[dict]:
        return [p.to_dict() for p in self.profiles.values()]

    def get_profile(self, name: str) -> dict | None:
        p = self.profiles.get(name)
        return p.to_dict() if p else None
