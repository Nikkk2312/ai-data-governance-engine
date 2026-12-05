"""Scoring audit trail: show what each record's score is made of.

Where the terms of a score are known, the breakdown is the real one:

- ``icp_score``: the per-dimension scores the ICP stage stored next to it.
- ``composite``: the four quality dimensions and the stored reasons.
- ``<model>_score``: the criteria of the scoring model that wrote the column,
  applied to the record again.

For any other score column the terms are not known. The breakdown is then a
short list of general signals read from the record, and it says so.
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd

from engine.columns import as_percent, is_derived, is_filled, seniority_key, text, title_column, website_columns
from engine.title_standardization import classify_title

QUALITY_DIMENSIONS = ("completeness", "consistency", "connectedness", "currentness")
_BUILT_IN_MODELS = ("gtm_lead_score", "data_quality_score")

NO_BREAKDOWN_NOTE = (
    "No stored breakdown for this score. These are general signals read from the record, "
    "not the terms of the model that produced the score."
)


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


def _number(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if number != number else number


class ScoreExplanation:
    """Detailed explanation of a single record's score."""

    def __init__(self, record_id, model_name: str, total_score: float,
                 tier: str, breakdown: list[dict]):
        self.record_id = record_id
        self.model_name = model_name
        self.total_score = total_score
        self.tier = tier
        self.breakdown = breakdown  # [{criterion, points, max_points, reason}]
        self.timestamp = datetime.now().isoformat()

    def to_dict(self) -> dict:
        return {
            "record_id": self.record_id,
            "model": self.model_name,
            "score": self.total_score,
            "tier": self.tier,
            "breakdown": self.breakdown,
            "timestamp": self.timestamp,
        }


class ScoringAuditTrail:
    """Tracks and explains all scoring decisions."""

    def __init__(self):
        self.explanations: list[ScoreExplanation] = []
        self.model_versions: dict[str, int] = {}

    def record_explanation(self, record_id, model_name: str, total_score: float,
                           tier: str, breakdown: list[dict]):
        """Record a scoring explanation."""
        explanation = ScoreExplanation(record_id, model_name, total_score, tier, breakdown)
        self.explanations.append(explanation)
        self.model_versions[model_name] = self.model_versions.get(model_name, 0) + 1

    def explain_scores(self, df: pd.DataFrame, score_col: str = None,
                       tier_col: str = None, model=None, limit: int = 20) -> list[dict]:
        """Explain the scores of the first ``limit`` records.

        ``model`` may be the ``ScoringModel`` that produced ``score_col``. When
        it is left out, the model that last wrote that column in this process
        is used, or one of the built-in models with a matching name.

        Each explanation says in ``source`` where its factors come from:
        "icp_dimensions", "quality_dimensions", "scoring_model:<name>" or
        "record_signals" (general signals, with a note).
        """
        if not score_col:
            score_col = self._find_score_col(df)
        if not score_col or score_col not in df.columns:
            return []

        if not tier_col:
            tier_col = self._find_tier_col(df, score_col)

        model = model or self._model_for(score_col)
        domain_cols = list(website_columns(df)) + [
            c for c in df.columns if str(c).lower() in ("domain", "company_domain", "website_canonical")
            and c not in website_columns(df)]
        title_col = title_column(df)
        dimension_cols = [c for c in df.columns
                          if str(c).startswith("icp_") and c not in ("icp_score", "icp_tier")]

        explanations = []
        head = df.iloc[:max(int(limit), 0)]
        for idx, row in zip(head.index, head.to_dict("records")):
            raw_score = _number(row.get(score_col))
            tier = text(row.get(tier_col)) if tier_col and tier_col in df.columns else ""
            note = None

            if model is not None:
                breakdown, source, note = self._model_breakdown(model, row, raw_score)
            elif str(score_col).lower() == "icp_score" and dimension_cols:
                breakdown, source = self._dimension_breakdown(row, dimension_cols), "icp_dimensions"
            elif str(score_col).lower() == "composite" and all(d in df.columns for d in QUALITY_DIMENSIONS):
                breakdown, source = self._dimension_breakdown(row, list(QUALITY_DIMENSIONS)), "quality_dimensions"
                if is_filled(row.get("score_reasons")):
                    note = f"Held back by: {text(row.get('score_reasons'))}"
            else:
                breakdown, source = None, "record_signals"

            if breakdown is None:
                breakdown = self._build_breakdown(row, df.columns, domain_cols=domain_cols, title_col=title_col)
                source = "record_signals"
                note = note or NO_BREAKDOWN_NOTE

            explanation = {
                "record_index": _index_label(idx),
                "score": raw_score,
                "score_percent": None if raw_score is None else round(as_percent(raw_score), 1),
                "tier": tier,
                "factors": breakdown,
                "top_positive": sorted((b for b in breakdown if b.get("impact") == "positive"),
                                       key=lambda b: -(b.get("points") or 0))[:3],
                "top_negative": sorted((b for b in breakdown if b.get("impact") == "negative"),
                                       key=lambda b: (b.get("points") or 0))[:3],
                "source": source,
                "score_column": score_col,
            }
            if note:
                explanation["note"] = note
            explanations.append(explanation)

        return explanations

    def _find_score_col(self, df: pd.DataFrame) -> str | None:
        by_name = {str(c).lower(): c for c in df.columns}
        if "icp_score" in by_name:
            return by_name["icp_score"]
        for col in df.columns:
            if "score" in str(col).lower() and "icp" in str(col).lower() and not str(col).lower().startswith("icp_"):
                return col
        for col in df.columns:
            if self._model_for(col) is not None:
                return col
        if "composite" in by_name:
            return by_name["composite"]
        for col in df.columns:
            lower = str(col).lower()
            if lower.endswith("_score") and not is_derived(col) and not lower.startswith("icp_"):
                return col
        return None

    def _find_tier_col(self, df: pd.DataFrame, score_col: str) -> str | None:
        """The tier that belongs to the score column, then any tier column."""
        base = str(score_col)[:-len("_score")] if str(score_col).endswith("_score") else None
        if base and f"{base}_tier" in df.columns:
            return f"{base}_tier"
        if str(score_col).lower() == "composite" and "tier" in df.columns:
            return "tier"
        for col in df.columns:
            if "tier" in str(col).lower():
                return col
        return None

    def _model_for(self, score_col):
        """The scoring model behind a "<name>_score" column, when it can be known."""
        from engine import scoring_models

        model = scoring_models.model_for_score_column(score_col)
        if model is not None:
            return model
        name = str(score_col)[:-len("_score")] if str(score_col).endswith("_score") else ""
        if name == "gtm_lead_score":
            return scoring_models.create_gtm_scoring_model()
        if name == "data_quality_score":
            return scoring_models.create_data_quality_scoring_model()
        return None

    def _model_breakdown(self, model, row: dict, stored_score: float | None):
        """The model's own breakdown for a record, or nothing when it does not give the stored score."""
        result = model.score_record(row)
        if stored_score is None or abs(result["score"] - stored_score) > 0.11:
            return None, "record_signals", (
                f"The stored score does not match what the model '{model.name}' gives for this "
                f"record now, so its breakdown is not shown. " + NO_BREAKDOWN_NOTE)
        factors = []
        for item in result["breakdown"]:
            points = item.get("points", 0)
            factors.append({
                "factor": item.get("criterion"),
                "field": item.get("field"),
                "points": points,
                "value": f"{points:+g} points",
                "impact": "positive" if points > 0 else ("negative" if points < 0 else "neutral"),
                "reason": item.get("reason") or "No points from this criterion",
            })
        return factors, f"scoring_model:{model.name}", None

    def _dimension_breakdown(self, row: dict, dimension_cols: list) -> list[dict]:
        """One factor per stored dimension score (each is a fraction from 0 to 1)."""
        factors = []
        for col in dimension_cols:
            value = _number(row.get(col))
            if value is None:
                factors.append({"factor": str(col), "points": None, "value": "not scored",
                                "impact": "neutral", "reason": f"{col} has no stored score"})
                continue
            factors.append({
                "factor": str(col),
                "points": value,
                "value": f"{value:.0%}",
                "impact": "positive" if value >= 0.6 else ("negative" if value < 0.4 else "neutral"),
                "reason": f"{col} scored {value:.2f} out of 1",
            })
        return factors

    def _build_breakdown(self, row, columns, domain_cols=None, title_col=None) -> list[dict]:
        """General signals read from a record. Not the terms of any scoring model."""
        factors = []
        get = row.get

        # Completeness of the fields that came with the data
        source_cols = [c for c in columns if not is_derived(c)]
        total_fields = len(source_cols)
        filled = sum(1 for col in source_cols if is_filled(get(col)))
        fill_rate = filled / total_fields if total_fields > 0 else 0

        factors.append({
            "factor": "data_completeness",
            "value": f"{fill_rate:.0%}",
            "impact": "positive" if fill_rate > 0.7 else "negative",
            "reason": f"{filled}/{total_fields} fields populated",
        })

        # Email quality
        email_cat = get("email_category") if is_filled(get("email_category")) else get("email_valid")
        if is_filled(email_cat):
            is_good = text(email_cat).lower() in ("valid", "true", "1")
            factors.append({
                "factor": "email_quality",
                "value": text(email_cat),
                "impact": "positive" if is_good else "negative",
                "reason": "Email check passed" if is_good else "Email not checked or not valid",
            })

        # Company/domain presence
        if domain_cols is None:
            domain_cols = [c for c in columns if "domain" in str(c).lower() and not is_derived(c)]
        has_domain = any(is_filled(get(c)) for c in domain_cols)
        factors.append({
            "factor": "domain_available",
            "value": str(has_domain),
            "impact": "positive" if has_domain else "negative",
            "reason": "Company domain on record" if has_domain else "No company domain on record",
        })

        # Seniority, read from the job title as whole words
        if title_col is None:
            title_col = next((c for c in ("title", "job_title") if c in columns), None)
        title = text(get(title_col)) if title_col is not None else ""
        if title:
            level = seniority_key(classify_title(title)["seniority"])
            is_senior = level in ("c_level", "vp", "director")
            factors.append({
                "factor": "seniority",
                "value": title[:50],
                "impact": "positive" if is_senior else "neutral",
                "reason": f"Senior title ({level})" if is_senior else "No senior rank in the title",
            })

        # ICP score if present (stored as a fraction, shown out of 100)
        icp = as_percent(get("icp_score"))
        if icp is not None:
            factors.append({
                "factor": "icp_fit",
                "value": str(round(icp, 1)),
                "impact": "positive" if icp > 60 else "negative",
                "reason": f"ICP fit score: {icp:.0f}/100",
            })

        return factors

    def get_stats(self) -> dict:
        return {
            "total_explanations": len(self.explanations),
            "models_used": list(self.model_versions.keys()),
        }

    def compare_scores(self, df: pd.DataFrame, score_col_a: str,
                       score_col_b: str) -> dict:
        """Compare two scoring models' outputs."""
        if score_col_a not in df.columns or score_col_b not in df.columns:
            return {"error": "Score columns not found"}

        a = pd.to_numeric(df[score_col_a], errors="coerce")
        b = pd.to_numeric(df[score_col_b], errors="coerce")

        correlation = a.corr(b)
        avg_diff = (a - b).mean()

        return {
            "model_a": score_col_a,
            "model_b": score_col_b,
            "correlation": round(float(correlation), 3) if pd.notna(correlation) else 0,
            "avg_difference": round(float(avg_diff), 2) if pd.notna(avg_diff) else 0,
            "model_a_avg": round(float(a.mean()), 1) if pd.notna(a.mean()) else 0,
            "model_b_avg": round(float(b.mean()), 1) if pd.notna(b.mean()) else 0,
            "records_compared": int((a.notna() & b.notna()).sum()),
        }
