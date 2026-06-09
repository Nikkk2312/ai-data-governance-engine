"""Buying stage classification — classify accounts into purchase funnel stages."""

from __future__ import annotations

from datetime import datetime

import pandas as pd


class BuyingStageClassifier:
    """Classifies accounts into buying stages based on signals and engagement."""

    STAGES = ["unaware", "awareness", "consideration", "decision", "purchase", "customer"]

    def __init__(self):
        self.stage_rules: list[dict] = self._default_rules()
        self.classifications: list[dict] = []

    def _default_rules(self) -> list[dict]:
        """Default stage classification rules based on available signals."""
        return [
            {
                "stage": "customer",
                "priority": 1,
                "conditions": [
                    {"type": "field_contains", "fields": ["status", "stage", "lifecycle"],
                     "values": ["customer", "won", "closed won", "active"]},
                ],
            },
            {
                "stage": "purchase",
                "priority": 2,
                "conditions": [
                    {"type": "field_contains", "fields": ["status", "stage", "lifecycle"],
                     "values": ["negotiation", "proposal", "contract", "closing"]},
                ],
            },
            {
                "stage": "decision",
                "priority": 3,
                "conditions": [
                    {"type": "score_above", "score_fields": ["icp_score", "lead_score", "score"],
                     "threshold": 75},
                    {"type": "field_contains", "fields": ["status", "stage"],
                     "values": ["decision", "evaluation", "demo", "trial"]},
                ],
            },
            {
                "stage": "consideration",
                "priority": 4,
                "conditions": [
                    {"type": "score_above", "score_fields": ["icp_score", "lead_score", "score"],
                     "threshold": 50},
                    {"type": "field_contains", "fields": ["status", "stage"],
                     "values": ["consideration", "interested", "qualified", "mql"]},
                ],
            },
            {
                "stage": "awareness",
                "priority": 5,
                "conditions": [
                    {"type": "score_above", "score_fields": ["icp_score", "lead_score", "score"],
                     "threshold": 25},
                    {"type": "has_engagement", "fields": ["last_activity", "last_touch",
                                                          "last_email_open", "website_visits"]},
                ],
            },
            {
                "stage": "unaware",
                "priority": 6,
                "conditions": [
                    {"type": "default"},
                ],
            },
        ]

    def classify(self, df: pd.DataFrame) -> pd.DataFrame:
        """Classify each row into a buying stage."""
        df = df.copy()
        stages = []
        reasons = []

        for _, row in df.iterrows():
            stage, reason = self._classify_row(row, df.columns)
            stages.append(stage)
            reasons.append(reason)

        df["buying_stage"] = stages
        df["buying_stage_reason"] = reasons

        # Numeric stage for ordering/scoring
        stage_order = {s: i for i, s in enumerate(self.STAGES)}
        df["buying_stage_score"] = df["buying_stage"].map(stage_order)

        return df

    def _classify_row(self, row: pd.Series, columns: list) -> tuple[str, str]:
        """Classify a single row."""
        for rule in sorted(self.stage_rules, key=lambda r: r["priority"]):
            for condition in rule["conditions"]:
                if self._check_condition(condition, row, columns):
                    return rule["stage"], self._explain_condition(condition)

        return "unaware", "default classification"

    def _check_condition(self, condition: dict, row: pd.Series, columns: list) -> bool:
        """Check if a condition is met."""
        cond_type = condition["type"]

        if cond_type == "default":
            return True

        elif cond_type == "field_contains":
            fields = condition["fields"]
            values = [v.lower() for v in condition["values"]]
            for field in fields:
                matching_cols = [c for c in columns if field in c.lower()]
                for col in matching_cols:
                    val = str(row.get(col, "")).lower().strip()
                    if any(v in val for v in values):
                        return True

        elif cond_type == "score_above":
            threshold = condition["threshold"]
            for field in condition["score_fields"]:
                matching_cols = [c for c in columns if field in c.lower()]
                for col in matching_cols:
                    try:
                        score = float(row.get(col, 0))
                        if score >= threshold:
                            return True
                    except (ValueError, TypeError):
                        continue

        elif cond_type == "has_engagement":
            for field in condition["fields"]:
                matching_cols = [c for c in columns if field in c.lower()]
                for col in matching_cols:
                    val = row.get(col)
                    if pd.notna(val) and str(val).strip():
                        return True

        return False

    def _explain_condition(self, condition: dict) -> str:
        cond_type = condition["type"]
        if cond_type == "field_contains":
            return f"matched field values: {condition['values'][:3]}"
        elif cond_type == "score_above":
            return f"score above {condition['threshold']}"
        elif cond_type == "has_engagement":
            return "engagement activity detected"
        return "default"

    def get_stage_distribution(self, df: pd.DataFrame) -> dict:
        """Get buying stage distribution from a classified DataFrame."""
        if "buying_stage" not in df.columns:
            df = self.classify(df)

        dist = df["buying_stage"].value_counts().to_dict()
        total = len(df)

        return {
            "distribution": dist,
            "percentages": {k: round(v / total * 100, 1) for k, v in dist.items()},
            "total_classified": total,
            "funnel_summary": {
                "top_of_funnel": dist.get("unaware", 0) + dist.get("awareness", 0),
                "mid_funnel": dist.get("consideration", 0) + dist.get("decision", 0),
                "bottom_of_funnel": dist.get("purchase", 0) + dist.get("customer", 0),
            },
        }

    def get_stage_transitions(self, df_before: pd.DataFrame, df_after: pd.DataFrame) -> dict:
        """Compare stage changes between two snapshots."""
        if "buying_stage" not in df_before.columns:
            df_before = self.classify(df_before)
        if "buying_stage" not in df_after.columns:
            df_after = self.classify(df_after)

        stage_order = {s: i for i, s in enumerate(self.STAGES)}
        transitions = {"advanced": 0, "regressed": 0, "unchanged": 0}

        common_idx = df_before.index.intersection(df_after.index)
        for idx in common_idx:
            before_stage = stage_order.get(df_before.at[idx, "buying_stage"], 0)
            after_stage = stage_order.get(df_after.at[idx, "buying_stage"], 0)
            if after_stage > before_stage:
                transitions["advanced"] += 1
            elif after_stage < before_stage:
                transitions["regressed"] += 1
            else:
                transitions["unchanged"] += 1

        return transitions
