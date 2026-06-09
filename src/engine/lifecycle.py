"""Lifecycle stage management — track and advance leads through marketing/sales stages."""

from __future__ import annotations

from datetime import datetime

import pandas as pd


LIFECYCLE_STAGES = [
    "subscriber",
    "lead",
    "marketing_qualified",
    "sales_qualified",
    "opportunity",
    "customer",
    "evangelist",
    "churned",
]

STAGE_ORDER = {stage: i for i, stage in enumerate(LIFECYCLE_STAGES)}


class LifecycleManager:
    """Manages lifecycle stage assignments and transitions."""

    def __init__(self):
        self.transition_rules: list[dict] = self._default_rules()
        self.transition_log: list[dict] = []

    def _default_rules(self) -> list[dict]:
        """Default auto-advancement rules."""
        return [
            {
                "from_stage": "subscriber",
                "to_stage": "lead",
                "conditions": {"min_score": 20, "required_fields": ["email", "company"]},
            },
            {
                "from_stage": "lead",
                "to_stage": "marketing_qualified",
                "conditions": {"min_score": 50, "required_fields": ["email", "company", "title"]},
            },
            {
                "from_stage": "marketing_qualified",
                "to_stage": "sales_qualified",
                "conditions": {"min_score": 70},
            },
            {
                "from_stage": "sales_qualified",
                "to_stage": "opportunity",
                "conditions": {"min_score": 85},
            },
        ]

    def assign_stages(self, df: pd.DataFrame) -> pd.DataFrame:
        """Assign lifecycle stages based on data completeness and scoring."""
        df = df.copy()

        score_col = self._find_score_col(df)
        stages = []

        for idx, row in df.iterrows():
            stage = self._determine_stage(row, df.columns, score_col)
            stages.append(stage)

        df["lifecycle_stage"] = stages
        df["lifecycle_stage_order"] = df["lifecycle_stage"].map(STAGE_ORDER)

        return df

    def advance_stages(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        """Auto-advance stages based on rules. Returns updated df and transition report."""
        if "lifecycle_stage" not in df.columns:
            df = self.assign_stages(df)

        df = df.copy()
        transitions = []
        score_col = self._find_score_col(df)

        for idx, row in df.iterrows():
            current_stage = row.get("lifecycle_stage", "subscriber")

            for rule in self.transition_rules:
                if rule["from_stage"] != current_stage:
                    continue

                conditions = rule["conditions"]
                met = True

                # Check minimum score
                if "min_score" in conditions and score_col:
                    score = pd.to_numeric(row.get(score_col, 0), errors="coerce") or 0
                    if score < conditions["min_score"]:
                        met = False

                # Check required fields
                if "required_fields" in conditions and met:
                    for field in conditions["required_fields"]:
                        col = self._find_col_in_row(row, df.columns, field)
                        if not col or pd.isna(row.get(col)) or str(row.get(col)).strip() == "":
                            met = False
                            break

                if met:
                    df.at[idx, "lifecycle_stage"] = rule["to_stage"]
                    df.at[idx, "lifecycle_stage_order"] = STAGE_ORDER.get(rule["to_stage"], 0)
                    transitions.append({
                        "index": int(idx),
                        "from": current_stage,
                        "to": rule["to_stage"],
                    })
                    self.transition_log.append({
                        "index": int(idx),
                        "from": current_stage,
                        "to": rule["to_stage"],
                        "timestamp": datetime.now().isoformat(),
                    })
                    break

        report = {
            "total_transitions": len(transitions),
            "by_stage": {},
        }
        for t in transitions:
            key = f"{t['from']} -> {t['to']}"
            report["by_stage"][key] = report["by_stage"].get(key, 0) + 1

        return df, report

    def get_funnel(self, df: pd.DataFrame) -> dict:
        """Get lifecycle funnel metrics."""
        if "lifecycle_stage" not in df.columns:
            df = self.assign_stages(df)

        dist = df["lifecycle_stage"].value_counts().to_dict()
        total = len(df)

        # Compute conversion rates between stages
        conversions = {}
        for i in range(len(LIFECYCLE_STAGES) - 1):
            from_stage = LIFECYCLE_STAGES[i]
            to_stage = LIFECYCLE_STAGES[i + 1]
            from_count = sum(1 for s, c in dist.items() if STAGE_ORDER.get(s, 0) >= STAGE_ORDER[from_stage])
            to_count = sum(1 for s, c in dist.items() if STAGE_ORDER.get(s, 0) >= STAGE_ORDER[to_stage])
            actual_from = sum(c for s, c in dist.items() if STAGE_ORDER.get(s, 0) >= STAGE_ORDER[from_stage])
            actual_to = sum(c for s, c in dist.items() if STAGE_ORDER.get(s, 0) >= STAGE_ORDER[to_stage])
            if actual_from > 0:
                conversions[f"{from_stage}_to_{to_stage}"] = round(actual_to / actual_from, 3)

        return {
            "stage_distribution": dist,
            "stage_percentages": {k: round(v / total * 100, 1) for k, v in dist.items()},
            "conversion_rates": conversions,
            "total_records": total,
        }

    def _determine_stage(self, row: pd.Series, columns, score_col: str | None) -> str:
        """Determine the lifecycle stage for a single record."""
        score = 0
        if score_col:
            score = pd.to_numeric(row.get(score_col, 0), errors="coerce") or 0

        # Check for existing lifecycle/status field
        for col in columns:
            if "lifecycle" in col.lower() or "status" in col.lower():
                val = str(row.get(col, "")).lower().strip()
                for stage in LIFECYCLE_STAGES:
                    if stage in val:
                        return stage
                if "customer" in val or "won" in val:
                    return "customer"
                if "opportunity" in val or "opp" in val:
                    return "opportunity"

        # Score-based assignment
        if score >= 85:
            return "sales_qualified"
        elif score >= 60:
            return "marketing_qualified"
        elif score >= 30:
            return "lead"
        return "subscriber"

    def _find_score_col(self, df: pd.DataFrame) -> str | None:
        for col in df.columns:
            if "icp_score" in col.lower():
                return col
        for col in df.columns:
            if "score" in col.lower() and "lifecycle" not in col.lower():
                return col
        return None

    def _find_col_in_row(self, row, columns, keyword: str) -> str | None:
        for col in columns:
            if keyword in col.lower():
                return col
        return None

    def get_stats(self) -> dict:
        return {
            "total_transitions": len(self.transition_log),
            "rules_count": len(self.transition_rules),
            "recent_transitions": self.transition_log[-10:],
        }
