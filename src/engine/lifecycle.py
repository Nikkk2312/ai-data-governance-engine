"""Lifecycle stage management: track and advance leads through marketing and sales stages.

Scores are read as 0 to 100. ``icp_score`` is stored as a fraction (0 to 1), so
every score goes through ``engine.columns.as_percent`` first. A record with no
score never passes a minimum-score rule.
"""

from __future__ import annotations

import re
from datetime import datetime

import pandas as pd

from engine.columns import (
    as_percent, company_columns, is_derived, is_filled, primary_email_column, text, title_column,
)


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

# The funnel itself. "churned" is not a step after "evangelist": a churned
# record was a customer once, so in funnel maths it has reached "customer".
FUNNEL_STAGES = [s for s in LIFECYCLE_STAGES if s != "churned"]

# Columns that may already hold a stage. Exact names only, so "email_status"
# or "lifecycle_stage_order" are never read as a stage.
_STAGE_COLUMNS = (
    "lifecycle_stage", "lifecyclestage", "lifecycle", "lifecycle_status", "lead_status",
    "leadstatus", "lead_stage", "contact_status", "contact_stage", "funnel_stage", "stage", "status",
)

# Whole labels, after lower-casing and turning "_", "-" and "/" into spaces.
_STAGE_LABELS = {
    "subscriber": "subscriber",
    "lead": "lead", "new lead": "lead", "open lead": "lead",
    "mql": "marketing_qualified", "marketing qualified": "marketing_qualified",
    "marketing qualified lead": "marketing_qualified",
    "sql": "sales_qualified", "sales qualified": "sales_qualified",
    "sales qualified lead": "sales_qualified",
    "opportunity": "opportunity", "opp": "opportunity",
    "customer": "customer", "won": "customer", "closed won": "customer",
    "evangelist": "evangelist",
    "churned": "churned",
}

# Whole-word phrases to look for inside longer text. The first hit wins, so the
# specific phrases sit above the short ones ("marketing qualified" above "lead").
_STAGE_PHRASES = [
    ("marketing qualified", "marketing_qualified"), ("mql", "marketing_qualified"),
    ("sales qualified", "sales_qualified"), ("sql", "sales_qualified"),
    ("closed won", "customer"), ("opportunity", "opportunity"), ("customer", "customer"),
    ("evangelist", "evangelist"), ("churned", "churned"), ("subscriber", "subscriber"),
    ("lead", "lead"),
]


def stage_from_label(value) -> str | None:
    """The lifecycle stage a status label names, or None when it names none.

    "Marketing Qualified Lead" gives "marketing_qualified", "SQL" gives
    "sales_qualified", and "Dropped" gives None (the "opp" inside it is not a word).
    """
    label = re.sub(r"[\s_\-/]+", " ", text(value).lower()).strip()
    if not label:
        return None
    if label in _STAGE_LABELS:
        return _STAGE_LABELS[label]
    for phrase, stage in _STAGE_PHRASES:
        if re.search(rf"(?<![a-z0-9]){re.escape(phrase)}(?![a-z0-9])", label):
            return stage
    return None


def _index_label(idx):
    """An index label that is safe to put in a report: whole numbers stay numbers."""
    try:
        if isinstance(idx, bool):
            return str(idx)
        if float(idx) == int(idx):
            return int(idx)
    except (TypeError, ValueError, OverflowError):
        pass
    return str(idx)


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
        """Assign lifecycle stages based on an existing status column or the score."""
        df = df.copy()

        score_col = self._find_score_col(df)
        stage_cols = self._stage_columns(df)
        stages = [
            self._determine_stage(df.iloc[position], stage_cols, score_col)
            for position in range(len(df))
        ]

        df["lifecycle_stage"] = pd.Series(stages, index=df.index, dtype=object)
        df["lifecycle_stage_order"] = df["lifecycle_stage"].map(STAGE_ORDER)

        return df

    def advance_stages(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        """Auto-advance stages based on rules. Returns updated df and transition report.

        A rule with a minimum score only fires for a record that has a score at
        or above it. With no score column, or an empty score, nothing advances.
        """
        if "lifecycle_stage" not in df.columns:
            df = self.assign_stages(df)

        df = df.copy()
        df["lifecycle_stage"] = df["lifecycle_stage"].astype(object)
        if "lifecycle_stage_order" not in df.columns:
            df["lifecycle_stage_order"] = df["lifecycle_stage"].map(STAGE_ORDER)
        df["lifecycle_stage_order"] = df["lifecycle_stage_order"].astype(object)

        transitions = []
        score_col = self._find_score_col(df)
        stage_pos = df.columns.get_loc("lifecycle_stage")
        order_pos = df.columns.get_loc("lifecycle_stage_order")

        for position in range(len(df)):
            row = df.iloc[position]
            idx = df.index[position]
            current_stage = stage_from_label(row["lifecycle_stage"]) or text(row["lifecycle_stage"])

            for rule in self.transition_rules:
                if rule["from_stage"] != current_stage:
                    continue

                conditions = rule.get("conditions", {})
                met = True

                # Check minimum score. No score means the minimum is not met.
                if "min_score" in conditions:
                    score = as_percent(row[score_col]) if score_col else None
                    if score is None or score < conditions["min_score"]:
                        met = False

                # Check required fields
                if "required_fields" in conditions and met:
                    for field in conditions["required_fields"]:
                        col = self._find_col_in_row(row, df.columns, field)
                        if not col or not is_filled(row[col]):
                            met = False
                            break

                if met:
                    df.iat[position, stage_pos] = rule["to_stage"]
                    df.iat[position, order_pos] = STAGE_ORDER.get(rule["to_stage"], 0)
                    transitions.append({
                        "index": _index_label(idx),
                        "from": current_stage,
                        "to": rule["to_stage"],
                    })
                    self.transition_log.append({
                        "index": _index_label(idx),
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
        """Get lifecycle funnel metrics.

        Conversion rates cover the funnel from "subscriber" to "evangelist".
        Churned records count as having reached "customer", not "evangelist",
        and are reported on their own as ``churn_rate``.
        """
        if "lifecycle_stage" not in df.columns:
            df = self.assign_stages(df)

        dist = df["lifecycle_stage"].value_counts().to_dict()
        total = len(df)

        def reached(stage) -> int:
            if stage == "churned":
                return STAGE_ORDER["customer"]
            return STAGE_ORDER.get(stage, 0)

        # Compute conversion rates between funnel stages
        conversions = {}
        for from_stage, to_stage in zip(FUNNEL_STAGES, FUNNEL_STAGES[1:]):
            actual_from = sum(c for s, c in dist.items() if reached(s) >= STAGE_ORDER[from_stage])
            actual_to = sum(c for s, c in dist.items() if reached(s) >= STAGE_ORDER[to_stage])
            if actual_from > 0:
                conversions[f"{from_stage}_to_{to_stage}"] = round(actual_to / actual_from, 3)

        ever_customers = sum(c for s, c in dist.items() if reached(s) >= STAGE_ORDER["customer"])
        churned = int(dist.get("churned", 0))

        return {
            "stage_distribution": dist,
            "stage_percentages": {k: round(v / total * 100, 1) for k, v in dist.items()},
            "conversion_rates": conversions,
            "churn_rate": round(churned / ever_customers, 3) if ever_customers else 0.0,
            "total_records": total,
        }

    def _stage_columns(self, df: pd.DataFrame) -> list:
        """Columns that may already hold a stage, most specific name first."""
        by_name = {str(c).lower(): c for c in df.columns}
        return [by_name[name] for name in _STAGE_COLUMNS if name in by_name]

    def _determine_stage(self, row: pd.Series, columns, score_col: str | None) -> str:
        """Determine the lifecycle stage for a single record.

        ``columns`` are the status columns to read first. A label that names no
        stage is ignored and the score decides.
        """
        wanted = set(_STAGE_COLUMNS)
        for col in columns:
            if str(col).lower() not in wanted:
                continue
            stage = stage_from_label(row.get(col))
            if stage:
                return stage

        # Score-based assignment
        score = as_percent(row.get(score_col)) if score_col else None
        if score is None:
            return "subscriber"
        if score >= 85:
            return "sales_qualified"
        elif score >= 60:
            return "marketing_qualified"
        elif score >= 30:
            return "lead"
        return "subscriber"

    def _find_score_col(self, df: pd.DataFrame) -> str | None:
        by_name = {str(c).lower(): c for c in df.columns}
        for name in ("icp_score", "lead_score", "score"):
            if name in by_name:
                return by_name[name]
        for col in df.columns:
            lower = str(col).lower()
            if "icp_score" in lower:
                return col
        for col in df.columns:
            lower = str(col).lower()
            if "score" not in lower or "lifecycle" in lower or is_derived(col):
                continue
            if pd.api.types.is_numeric_dtype(df[col].dtype) and not pd.api.types.is_bool_dtype(df[col].dtype):
                return col
        return None

    def _find_col_in_row(self, row, columns, keyword: str) -> str | None:
        """The source column for a required field ("email", "company", "title", or a column name)."""
        frame = pd.DataFrame(columns=list(columns))
        keyword = str(keyword).lower()
        if keyword == "email":
            # No values here to sniff, so the name alone decides
            found = primary_email_column(frame, prefer_normalized=False)
            if found:
                return found
        elif keyword == "company":
            found = company_columns(frame)
            if found:
                return found[0]
        elif keyword == "title":
            found = title_column(frame)
            if found:
                return found
        for col in columns:
            if str(col).lower() == keyword:
                return col
        for col in columns:
            if keyword in str(col).lower() and not is_derived(col):
                return col
        return None

    def get_stats(self) -> dict:
        return {
            "total_transitions": len(self.transition_log),
            "rules_count": len(self.transition_rules),
            "recent_transitions": self.transition_log[-10:],
        }
