"""Scoring audit trail — explain why each record received its score."""

from __future__ import annotations

import json
from datetime import datetime

import pandas as pd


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

    def explain_scores(self, df: pd.DataFrame, score_col: str = None,
                       tier_col: str = None) -> list[dict]:
        """Generate explanations for scored records in a DataFrame."""
        if not score_col:
            # Find score column
            for col in df.columns:
                if "score" in col.lower() and "icp" in col.lower():
                    score_col = col
                    break
            if not score_col:
                for col in df.columns:
                    if col.endswith("_score"):
                        score_col = col
                        break

        if not tier_col:
            for col in df.columns:
                if "tier" in col.lower():
                    tier_col = col
                    break

        if not score_col or score_col not in df.columns:
            return []

        explanations = []
        for idx, row in df.head(20).iterrows():
            score = row.get(score_col, 0)
            tier = str(row.get(tier_col, "")) if tier_col and tier_col in df.columns else ""

            # Build breakdown from available data
            breakdown = self._build_breakdown(row, df.columns)

            explanation = {
                "record_index": int(idx) if isinstance(idx, (int, float)) else str(idx),
                "score": float(score) if pd.notna(score) else 0,
                "tier": tier,
                "factors": breakdown,
                "top_positive": [b for b in breakdown if b.get("impact") == "positive"][:3],
                "top_negative": [b for b in breakdown if b.get("impact") == "negative"][:3],
            }
            explanations.append(explanation)

        return explanations

    def _build_breakdown(self, row: pd.Series, columns) -> list[dict]:
        """Build a score breakdown from a record's fields."""
        factors = []

        # Check completeness-related fields
        total_fields = len(columns)
        filled = sum(1 for col in columns if pd.notna(row.get(col)))
        fill_rate = filled / total_fields if total_fields > 0 else 0

        factors.append({
            "factor": "data_completeness",
            "value": f"{fill_rate:.0%}",
            "impact": "positive" if fill_rate > 0.7 else "negative",
            "reason": f"{filled}/{total_fields} fields populated",
        })

        # Email quality
        email_cat = row.get("email_category", row.get("email_valid", None))
        if email_cat is not None:
            is_good = str(email_cat).lower() in ("valid", "true", "1")
            factors.append({
                "factor": "email_quality",
                "value": str(email_cat),
                "impact": "positive" if is_good else "negative",
                "reason": "Email verified" if is_good else "Email not verified/invalid",
            })

        # Company/domain presence
        has_domain = any(pd.notna(row.get(c)) for c in columns if "domain" in str(c).lower())
        factors.append({
            "factor": "domain_available",
            "value": str(has_domain),
            "impact": "positive" if has_domain else "negative",
            "reason": "Domain found — enables enrichment" if has_domain else "No domain — limits enrichment",
        })

        # Seniority
        title = str(row.get("title", row.get("job_title", ""))).lower()
        if title and title != "nan":
            is_senior = any(k in title for k in ["vp", "director", "chief", "head", "president", "cxo"])
            factors.append({
                "factor": "seniority",
                "value": title[:50],
                "impact": "positive" if is_senior else "neutral",
                "reason": "Senior decision-maker" if is_senior else "Non-senior role",
            })

        # ICP score if present
        icp = row.get("icp_score")
        if pd.notna(icp):
            factors.append({
                "factor": "icp_fit",
                "value": str(round(float(icp), 1)),
                "impact": "positive" if float(icp) > 60 else "negative",
                "reason": f"ICP fit score: {float(icp):.0f}/100",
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
            "records_compared": int(a.notna().sum()),
        }
