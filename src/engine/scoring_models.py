"""Custom scoring models: define criteria, weights, and scoring logic."""

from __future__ import annotations

from datetime import datetime

import pandas as pd

from engine.columns import is_filled, text
from engine.title_standardization import has_keyword


# The model that last wrote each "<name>_score" column in this process. The
# scoring audit uses it to rebuild the real breakdown of a stored score.
_MODELS_BY_SCORE_COLUMN: dict[str, "ScoringModel"] = {}

_FALSE_WORDS = {"none", "null", "nan", "false", "no", "n", "0"}


def model_for_score_column(column: str) -> "ScoringModel | None":
    """The scoring model that produced a score column, when it ran in this process."""
    return _MODELS_BY_SCORE_COLUMN.get(str(column))


def _key(value) -> str:
    """A value as text for comparison: lower case, "5.0" reads as "5", missing reads as ""."""
    if not is_filled(value):
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return text(value).lower()


def _contains(haystack: str, needle, whole_word: bool) -> bool:
    """Is ``needle`` in the text: as a whole word or phrase, or anywhere when ``whole_word`` is off."""
    needle = text(needle).lower()
    if not needle or not haystack:
        return False
    if whole_word:
        return has_keyword(haystack, [needle])
    return needle in haystack


class ScoringModel:
    """A configurable scoring model with weighted criteria.

    Supports:
    - Numeric range scoring (e.g., employee_count 50-500 = 10 points)
    - Categorical scoring (e.g., industry = "SaaS" = 10 points)
    - Boolean scoring (e.g., has_email = 5 points)
    - Negative scoring (subtract points for poor signals)
    - Tiered output (A/B/C/D based on thresholds)
    """

    def __init__(self, name: str, description: str = "", max_score: int = 100):
        self.name = name
        self.description = description
        self.max_score = max_score
        self.criteria: list[dict] = []
        self.tiers: list[dict] = [
            {"tier": "A", "min_score": 80},
            {"tier": "B", "min_score": 60},
            {"tier": "C", "min_score": 40},
            {"tier": "D", "min_score": 0},
        ]
        self.created_at = datetime.now().isoformat()
        self.last_breakdowns: list[list[dict]] = []

    def add_numeric_criterion(self, field: str, ranges: list[dict], weight: float = 1.0,
                             label: str = None):
        """Add a numeric range criterion.

        ranges: [{"min": 50, "max": 500, "points": 10}, {"min": 501, "max": 5000, "points": 7}]
        """
        self.criteria.append({
            "type": "numeric_range",
            "field": field,
            "ranges": ranges,
            "weight": weight,
            "label": label or field,
        })
        return self

    def add_categorical_criterion(self, field: str, values: dict[str, float], weight: float = 1.0,
                                 label: str = None):
        """Add a categorical criterion.

        values: {"SaaS": 10, "Technology": 8, "Finance": 7}
        """
        self.criteria.append({
            "type": "categorical",
            "field": field,
            "values": values,
            "weight": weight,
            "label": label or field,
        })
        return self

    def add_boolean_criterion(self, field: str, true_points: float, false_points: float = 0,
                            weight: float = 1.0, label: str = None):
        """Add a boolean criterion (field exists/is truthy = points)."""
        self.criteria.append({
            "type": "boolean",
            "field": field,
            "true_points": true_points,
            "false_points": false_points,
            "weight": weight,
            "label": label or field,
        })
        return self

    def add_contains_criterion(self, field: str, keywords: dict[str, float], weight: float = 1.0,
                              label: str = None, whole_word: bool = True):
        """Add a keyword-contains criterion.

        keywords: {"VP": 10, "Director": 8, "Manager": 5}

        Keywords match as whole words or phrases, so "cto" is not found inside
        "director". When several keywords match, the longest one counts. Pass
        ``whole_word=False`` to match any part of the text instead.
        """
        self.criteria.append({
            "type": "contains",
            "field": field,
            "keywords": keywords,
            "weight": weight,
            "label": label or field,
            "whole_word": whole_word,
        })
        return self

    def add_negative_criterion(self, field: str, condition: str, penalty: float,
                              value=None, label: str = None, whole_word: bool = True):
        """Add a negative scoring criterion.

        condition: "equals", "contains", "is_null", "is_empty"

        "is_null" and "is_empty" mean the same: the field is missing, NaN or
        blank. "equals" and "contains" need a value and never fire on a missing
        field. "contains" matches whole words unless ``whole_word=False``.
        """
        self.criteria.append({
            "type": "negative",
            "field": field,
            "condition": condition,
            "value": value,
            "penalty": penalty,
            "weight": 1.0,
            "label": label or f"penalty_{field}",
            "whole_word": whole_word,
        })
        return self

    def set_tiers(self, tiers: list[dict]):
        """Set custom tier thresholds. tiers: [{"tier": "A", "min_score": 80}, ...]"""
        self.tiers = sorted(tiers, key=lambda t: t["min_score"], reverse=True)
        return self

    def score_record(self, record: dict) -> dict:
        """Score a single record. Returns score breakdown."""
        total_points = 0
        max_possible = 0
        breakdown = []

        for criterion in self.criteria:
            field = criterion["field"]
            weight = criterion.get("weight", 1.0)
            value = record.get(field)
            points = 0
            reason = ""

            filled = is_filled(value)
            whole_word = criterion.get("whole_word", True)

            if criterion["type"] == "numeric_range":
                max_criterion = max((r["points"] for r in criterion["ranges"]), default=0) * weight
                max_possible += max_criterion
                if filled:
                    try:
                        num_val = float(value)
                        for r in criterion["ranges"]:
                            if r.get("min", float("-inf")) <= num_val <= r.get("max", float("inf")):
                                points = r["points"] * weight
                                reason = f"{field}={num_val} in range [{r.get('min')}-{r.get('max')}]"
                                break
                    except (ValueError, TypeError):
                        pass

            elif criterion["type"] == "categorical":
                max_criterion = max(criterion["values"].values(), default=0) * weight
                max_possible += max_criterion
                if filled:
                    str_val = _key(value)
                    for cat_val, cat_points in criterion["values"].items():
                        if str_val == _key(cat_val):
                            points = cat_points * weight
                            reason = f"{field}='{value}' matched"
                            break

            elif criterion["type"] == "boolean":
                max_criterion = criterion["true_points"] * weight
                max_possible += max_criterion
                # Present means filled and not a "no" value (False, 0, "false", "none")
                is_truthy = filled and value is not False and _key(value) not in _FALSE_WORDS
                if is_truthy:
                    points = criterion["true_points"] * weight
                    reason = f"{field} is present"
                else:
                    points = criterion["false_points"] * weight
                    reason = f"{field} is missing"

            elif criterion["type"] == "contains":
                max_criterion = max(criterion["keywords"].values(), default=0) * weight
                max_possible += max_criterion
                if filled:
                    str_val = text(value).lower()
                    # The longest keyword wins, so "svp" is not read as "vp"
                    # and "senior manager" is not read as "manager"
                    for kw, kw_points in sorted(criterion["keywords"].items(), key=lambda item: -len(str(item[0]))):
                        if _contains(str_val, kw, whole_word):
                            points = kw_points * weight
                            reason = f"{field} contains '{kw}'"
                            break

            elif criterion["type"] == "negative":
                condition = criterion["condition"]
                penalty = criterion["penalty"]
                wanted = criterion.get("value")
                triggered = False

                if condition in ("is_null", "is_empty"):
                    triggered = not filled
                elif condition == "equals":
                    # Needs a value to compare with, and never fires on a missing field
                    triggered = filled and is_filled(wanted) and _key(value) == _key(wanted)
                elif condition == "contains":
                    triggered = filled and is_filled(wanted) and _contains(text(value).lower(), wanted, whole_word)

                if triggered:
                    points = -penalty
                    reason = f"Penalty: {criterion['label']}"

            total_points += points
            if points != 0 or criterion["type"] != "negative":
                breakdown.append({
                    "criterion": criterion["label"],
                    "field": field,
                    "points": round(points, 2),
                    "reason": reason,
                })

        # Normalize to max_score
        normalized_score = (total_points / max_possible * self.max_score) if max_possible > 0 else 0
        normalized_score = max(0, min(self.max_score, normalized_score))

        # Determine tier: the highest threshold the score meets, whatever order the tiers are stored in
        tier = "D"
        for t in sorted(self.tiers, key=lambda t: t["min_score"], reverse=True):
            if normalized_score >= t["min_score"]:
                tier = t["tier"]
                break

        return {
            "score": round(normalized_score, 1),
            "tier": tier,
            "raw_points": round(total_points, 2),
            "max_possible": round(max_possible, 2),
            "breakdown": breakdown,
        }

    def score_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Score all records in a DataFrame.

        Adds ``<name>_score`` and ``<name>_tier``. The per-record breakdowns of
        the last run are kept in ``last_breakdowns`` (one list per row, in row
        order), and the model is remembered for its score column so that the
        scoring audit can explain each score from the same criteria.
        """
        df = df.copy()
        scores = []
        tiers = []
        breakdowns = []

        for record in df.to_dict("records"):
            result = self.score_record(record)
            scores.append(result["score"])
            tiers.append(result["tier"])
            breakdowns.append(result["breakdown"])

        df[f"{self.name}_score"] = pd.Series(scores, index=df.index, dtype=float)
        df[f"{self.name}_tier"] = pd.Series(tiers, index=df.index, dtype=object)

        self.last_breakdowns = breakdowns
        _MODELS_BY_SCORE_COLUMN[f"{self.name}_score"] = self

        return df

    def to_dict(self) -> dict:
        """Serialize model to dict."""
        return {
            "name": self.name,
            "description": self.description,
            "max_score": self.max_score,
            "criteria": self.criteria,
            "tiers": self.tiers,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ScoringModel":
        """Deserialize model from dict."""
        model = cls(data["name"], data.get("description", ""), data.get("max_score", 100))
        model.criteria = data.get("criteria", [])
        if data.get("tiers"):
            model.set_tiers(data["tiers"])  # sorted highest first, like set_tiers
        return model


def create_gtm_scoring_model() -> ScoringModel:
    """Create a pre-built GTM (Go-To-Market) lead scoring model."""
    model = ScoringModel("gtm_lead_score", "GTM lead scoring: company fit, seniority and contact data")

    # Company size
    model.add_numeric_criterion("employee_count", [
        {"min": 50, "max": 200, "points": 8},
        {"min": 201, "max": 1000, "points": 10},
        {"min": 1001, "max": 5000, "points": 7},
        {"min": 5001, "max": 50000, "points": 5},
    ], weight=1.5, label="Company Size")

    # Industry fit
    model.add_categorical_criterion("industry", {
        "saas": 10, "technology": 9, "software": 9,
        "fintech": 8, "finance": 7, "healthcare": 6,
        "consulting": 5, "media": 5, "education": 4,
    }, weight=1.2, label="Industry Fit")

    # Seniority / title
    model.add_contains_criterion("title", {
        "ceo": 10, "cto": 10, "cfo": 10, "coo": 10, "cmo": 10,
        "vp": 9, "vice president": 9, "svp": 9,
        "director": 8, "head of": 8,
        "senior manager": 6, "manager": 5,
    }, weight=1.3, label="Seniority Level")

    # Data completeness signals
    model.add_boolean_criterion("email", true_points=5, label="Has Email")
    model.add_boolean_criterion("phone", true_points=4, label="Has Phone")
    model.add_boolean_criterion("linkedin_url", true_points=3, label="Has LinkedIn")
    model.add_boolean_criterion("company", true_points=3, label="Has Company")

    # Negative signals
    model.add_negative_criterion("email", "contains", 5, value="gmail.com", label="Personal Email")
    model.add_negative_criterion("email", "contains", 5, value="yahoo.com", label="Personal Email")
    model.add_negative_criterion("title", "contains", 3, value="intern", label="Intern Title")
    model.add_negative_criterion("title", "contains", 3, value="student", label="Student Title")

    return model


def create_data_quality_scoring_model() -> ScoringModel:
    """Create a scoring model focused on data quality/readiness."""
    model = ScoringModel("data_quality_score", "Record-level data quality scoring")

    model.add_boolean_criterion("email_normalized", true_points=10, label="Valid Email")
    model.add_boolean_criterion("first_name", true_points=8, label="Has First Name")
    model.add_boolean_criterion("last_name", true_points=8, label="Has Last Name")
    model.add_boolean_criterion("company", true_points=8, label="Has Company")
    model.add_boolean_criterion("title", true_points=7, label="Has Title")
    model.add_boolean_criterion("phone", true_points=6, label="Has Phone")
    model.add_boolean_criterion("country", true_points=5, label="Has Country")
    model.add_boolean_criterion("industry", true_points=5, label="Has Industry")
    model.add_boolean_criterion("linkedin_url", true_points=4, label="Has LinkedIn")
    model.add_boolean_criterion("website", true_points=4, label="Has Website")

    # Negative: invalid data
    model.add_negative_criterion("email_category", "equals", 10, value="invalid", label="Invalid Email")
    model.add_negative_criterion("is_stale", "equals", 8, value="True", label="Stale Record")

    return model
