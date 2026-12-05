"""Buying stage classification: put each row into a purchase funnel stage with fixed rules.

The rules read status and stage columns, a few known score columns and
engagement columns. They are matched on whole column names and whole words,
so "Inactive" is not "active" and "quality_score" is not a lead score.
"""

from __future__ import annotations

import re

import pandas as pd

from engine.columns import as_percent, is_filled, text
from engine.title_standardization import has_keyword

# Columns this module adds. They are never read as input on a second run.
OUTPUT_COLUMNS = ("buying_stage", "buying_stage_reason", "buying_stage_score")

# A status or stage column about something other than the deal is not a funnel signal.
_NOT_FUNNEL_WORDS = {
    "email", "phone", "buying", "subscription", "verification", "validation", "consent", "sync",
    "enrichment", "import", "job", "payment", "billing", "mx", "smtp", "bounce", "delivery", "http",
}

_NO_WORDS = {"0", "false", "no", "none", "never", "n/a", "na"}


def _name_words(col) -> list[str]:
    return re.findall(r"[a-z0-9]+", str(col).lower())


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
        """Classify each row into a buying stage. Safe to run more than once."""
        df = df.copy()
        stages = []
        reasons = []
        columns = [c for c in df.columns if c not in OUTPUT_COLUMNS]

        for _, row in df.iterrows():
            stage, reason = self._classify_row(row, columns)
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

    def _funnel_columns(self, field: str, columns: list) -> list:
        """Columns for a status or stage field: the word appears whole in the name
        ("status", "lead_status", "deal stage") and the column is not about email,
        phone or another side topic."""
        wanted = str(field).lower()
        found = []
        for col in columns:
            if col in OUTPUT_COLUMNS:
                continue
            words = _name_words(col)
            if wanted in words and not (set(words) & _NOT_FUNNEL_WORDS):
                found.append(col)
        return found

    def _named_columns(self, field: str, columns: list, allow_suffix: bool = False) -> list:
        """Columns with exactly this name (case ignored), or the name plus a suffix
        such as "_date" when ``allow_suffix`` is set."""
        wanted = str(field).lower()
        found = []
        for col in columns:
            if col in OUTPUT_COLUMNS:
                continue
            lower = str(col).lower()
            if lower == wanted or (allow_suffix and lower.startswith(wanted + "_")):
                found.append(col)
        return found

    def _check_condition(self, condition: dict, row: pd.Series, columns: list) -> bool:
        """Check if a condition is met."""
        cond_type = condition["type"]

        if cond_type == "default":
            return True

        elif cond_type == "field_contains":
            values = [str(v).lower() for v in condition["values"]]
            for field in condition["fields"]:
                for col in self._funnel_columns(field, columns):
                    # Whole words only: "inactive" does not contain "active".
                    if has_keyword(text(row[col]).lower(), values):
                        return True

        elif cond_type == "score_above":
            threshold = condition["threshold"]
            for field in condition["score_fields"]:
                for col in self._named_columns(field, columns):
                    try:
                        score = float(row[col])
                    except (ValueError, TypeError):
                        continue
                    if str(col).lower() == "icp_score":
                        score = as_percent(score)  # stored as a fraction, 0 to 1
                    if score is not None and score >= threshold:
                        return True

        elif cond_type == "has_engagement":
            for field in condition["fields"]:
                for col in self._named_columns(field, columns, allow_suffix=True):
                    if self._is_engaged(row[col]):
                        return True

        return False

    @staticmethod
    def _is_engaged(value) -> bool:
        """True for a real engagement value: a count above 0 or a filled date. 0 and "no" are not."""
        if not is_filled(value) or isinstance(value, bool) and not value:
            return False
        try:
            return float(value) > 0
        except (TypeError, ValueError):
            return str(value).strip().lower() not in _NO_WORDS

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

        dist = {str(k): int(v) for k, v in df["buying_stage"].value_counts().items()}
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
        """Compare stage changes between two snapshots.

        Rows are matched on their index labels, or by position when a frame
        has repeated labels.
        """
        if "buying_stage" not in df_before.columns:
            df_before = self.classify(df_before)
        if "buying_stage" not in df_after.columns:
            df_after = self.classify(df_after)

        stage_order = {s: i for i, s in enumerate(self.STAGES)}
        transitions = {"advanced": 0, "regressed": 0, "unchanged": 0}

        before = df_before["buying_stage"].map(lambda s: stage_order.get(s, 0))
        after = df_after["buying_stage"].map(lambda s: stage_order.get(s, 0))
        if before.index.is_unique and after.index.is_unique:
            common_idx = before.index.intersection(after.index)
            before_stages = before.loc[common_idx].tolist()
            after_stages = after.loc[common_idx].tolist()
        else:
            shared = min(len(before), len(after))
            before_stages = before.iloc[:shared].tolist()
            after_stages = after.iloc[:shared].tolist()

        for before_stage, after_stage in zip(before_stages, after_stages):
            if after_stage > before_stage:
                transitions["advanced"] += 1
            elif after_stage < before_stage:
                transitions["regressed"] += 1
            else:
                transitions["unchanged"] += 1

        return transitions
