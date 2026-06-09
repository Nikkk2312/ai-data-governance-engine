"""Custom scoring models — define criteria, weights, and scoring logic."""

from __future__ import annotations

from datetime import datetime

import pandas as pd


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
                              label: str = None):
        """Add a keyword-contains criterion.

        keywords: {"VP": 10, "Director": 8, "Manager": 5}
        """
        self.criteria.append({
            "type": "contains",
            "field": field,
            "keywords": keywords,
            "weight": weight,
            "label": label or field,
        })
        return self

    def add_negative_criterion(self, field: str, condition: str, penalty: float,
                              value=None, label: str = None):
        """Add a negative scoring criterion.

        condition: "equals", "contains", "is_null", "is_empty"
        """
        self.criteria.append({
            "type": "negative",
            "field": field,
            "condition": condition,
            "value": value,
            "penalty": penalty,
            "weight": 1.0,
            "label": label or f"penalty_{field}",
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
            weight = criterion["weight"]
            value = record.get(field)
            points = 0
            reason = ""

            if criterion["type"] == "numeric_range":
                max_criterion = max(r["points"] for r in criterion["ranges"]) * weight
                max_possible += max_criterion
                if value is not None:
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
                max_criterion = max(criterion["values"].values()) * weight
                max_possible += max_criterion
                if value is not None:
                    str_val = str(value).lower().strip()
                    for cat_val, cat_points in criterion["values"].items():
                        if str_val == cat_val.lower():
                            points = cat_points * weight
                            reason = f"{field}='{value}' matched"
                            break

            elif criterion["type"] == "boolean":
                max_criterion = criterion["true_points"] * weight
                max_possible += max_criterion
                is_truthy = bool(value) and str(value).strip() not in ("", "none", "null", "nan")
                if is_truthy:
                    points = criterion["true_points"] * weight
                    reason = f"{field} is present"
                else:
                    points = criterion["false_points"] * weight
                    reason = f"{field} is missing"

            elif criterion["type"] == "contains":
                max_criterion = max(criterion["keywords"].values()) * weight
                max_possible += max_criterion
                if value is not None:
                    str_val = str(value).lower()
                    for kw, kw_points in criterion["keywords"].items():
                        if kw.lower() in str_val:
                            points = kw_points * weight
                            reason = f"{field} contains '{kw}'"
                            break

            elif criterion["type"] == "negative":
                condition = criterion["condition"]
                penalty = criterion["penalty"]
                triggered = False

                if condition == "is_null" and (value is None or str(value).strip() == ""):
                    triggered = True
                elif condition == "equals" and str(value).lower() == str(criterion.get("value", "")).lower():
                    triggered = True
                elif condition == "contains" and criterion.get("value") and str(criterion["value"]).lower() in str(value or "").lower():
                    triggered = True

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

        # Determine tier
        tier = "D"
        for t in self.tiers:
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
        """Score all records in a DataFrame."""
        df = df.copy()
        scores = []
        tiers = []
        breakdowns = []

        for _, row in df.iterrows():
            result = self.score_record(row.to_dict())
            scores.append(result["score"])
            tiers.append(result["tier"])
            breakdowns.append(result["breakdown"])

        df[f"{self.name}_score"] = scores
        df[f"{self.name}_tier"] = tiers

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
        model.tiers = data.get("tiers", model.tiers)
        return model


def create_gtm_scoring_model() -> ScoringModel:
    """Create a pre-built GTM (Go-To-Market) lead scoring model."""
    model = ScoringModel("gtm_lead_score", "GTM Lead Scoring — fit + engagement signals")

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
