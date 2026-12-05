"""Next best action engine: rule-based suggestions for sales reps.

Each rule is a fixed set of conditions (score, stage, signals, days since an
event). A rule fires only when every one of its conditions is met. A condition
the engine does not know, or one whose data is missing, never matches.
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd

from engine.columns import as_percent, is_filled, parse_dates, text

# Lifecycle stages come in a long form ("marketing_qualified") and a short
# form ("mql"). Both spellings mean the same stage here.
_STAGE_ALIASES = {
    "marketing_qualified": "mql", "marketing_qualified_lead": "mql", "mql": "mql",
    "sales_qualified": "sql", "sales_qualified_lead": "sql", "sql": "sql",
    "closed_lost": "closed_lost", "lost": "closed_lost",
    "closed_won": "customer", "won": "customer", "customer": "customer",
}

_KNOWN_CONDITIONS = {
    "score_min", "stage", "signal", "recency_hours", "days_inactive_min", "account_contacts_min",
    "industry_match", "last_action", "days_since_action", "days_since_close_min",
}


def _stage_key(stage) -> str:
    """One spelling per stage: "Sales Qualified", "sales_qualified" and "SQL" all give "sql"."""
    key = text(stage).lower().replace("-", "_").replace(" ", "_")
    return _STAGE_ALIASES.get(key, key)


def _number(value) -> float | None:
    """The value as a number, or None when it is missing or not a number."""
    if not is_filled(value) or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if number != number else number


def _signal_age_hours(signal) -> float | None:
    """Hours since a signal was seen, or None when the signal carries no time."""
    if not isinstance(signal, dict):
        return None
    hours = _number(signal.get("hours_ago"))
    if hours is not None:
        return hours
    for key in ("timestamp", "detected_at", "occurred_at", "date"):
        raw = signal.get(key)
        if not is_filled(raw):
            continue
        seen = parse_dates(pd.Series([raw])).iloc[0]
        if pd.isna(seen):
            return None
        # parse_dates gives UTC wall time for stamps that carry a timezone and
        # leaves plain stamps as they are, so each kind gets its own "now".
        now = pd.Timestamp.now(tz="UTC").tz_localize(None) if _has_timezone(raw) else pd.Timestamp.now()
        return (now - seen).total_seconds() / 3600
    return None


def _has_timezone(stamp) -> bool:
    if hasattr(stamp, "tzinfo"):
        return stamp.tzinfo is not None
    tail = str(stamp).strip()[10:]
    return tail.endswith(("Z", "z")) or "+" in tail or "-" in tail


class NextBestActionEngine:
    """Recommends the next best action for a lead/account based on signals and stage."""

    def __init__(self):
        self.action_rules: list[dict] = self._default_rules()
        self.action_history: list[dict] = []
        self.custom_rules: list[dict] = []

    def _default_rules(self) -> list[dict]:
        return [
            {
                "id": "hot_lead_call",
                "condition": {"score_min": 80, "stage": "mql"},
                "action": "Schedule a call",
                "priority": "urgent",
                "reasoning": "High-scoring MQL: immediate outreach maximizes conversion",
                "channel": "phone",
            },
            {
                "id": "pricing_page_followup",
                "condition": {"signal": "pricing_page_visit", "recency_hours": 24},
                "action": "Send pricing-focused email",
                "priority": "high",
                "reasoning": "Visited pricing page in last 24h: strong buying intent",
                "channel": "email",
            },
            {
                "id": "champion_change",
                "condition": {"signal": "champion_job_change"},
                "action": "Send congratulations + re-engage",
                "priority": "high",
                "reasoning": "Previous champion moved: warm intro opportunity at new company",
                "channel": "email",
            },
            {
                "id": "funding_outreach",
                "condition": {"signal": "funding_event"},
                "action": "Send funding congrats + pitch",
                "priority": "medium",
                "reasoning": "Fresh funding = budget available for new tools",
                "channel": "email",
            },
            {
                "id": "stale_lead_nurture",
                "condition": {"days_inactive_min": 30, "stage": "sql"},
                "action": "Add to nurture sequence",
                "priority": "low",
                "reasoning": "SQL gone cold: nurture to stay top of mind",
                "channel": "email_sequence",
            },
            {
                "id": "multi_thread",
                "condition": {"account_contacts_min": 3, "score_min": 60},
                "action": "Multi-thread into additional stakeholders",
                "priority": "medium",
                "reasoning": "Multiple contacts engaged: build buying committee coverage",
                "channel": "multi_channel",
            },
            {
                "id": "case_study_share",
                "condition": {"industry_match": True, "stage": "consideration"},
                "action": "Share relevant case study",
                "priority": "medium",
                "reasoning": "Industry-matched prospect in consideration: social proof accelerates",
                "channel": "email",
            },
            {
                "id": "demo_follow_up",
                "condition": {"last_action": "demo", "days_since_action": 3},
                "action": "Follow up on demo with proposal",
                "priority": "high",
                "reasoning": "3 days post-demo is ideal follow-up window",
                "channel": "email",
            },
            {
                "id": "re_engage_lost",
                "condition": {"stage": "closed_lost", "days_since_close_min": 90},
                "action": "Re-engagement campaign",
                "priority": "low",
                "reasoning": "90+ days since loss: circumstances may have changed",
                "channel": "email_sequence",
            },
            {
                "id": "expansion_upsell",
                "condition": {"stage": "customer", "signal": "expansion_signal"},
                "action": "Propose expansion/upsell",
                "priority": "high",
                "reasoning": "Existing customer showing expansion signals",
                "channel": "phone",
            },
        ]

    def recommend(self, lead_data: dict) -> list[dict]:
        """Get recommended next best actions for a lead/account."""
        recommendations = []
        lead_data = lead_data if isinstance(lead_data, dict) else {}

        # "score" and "lead_score" are read as given (0 to 100). "icp_score" is
        # stored as a fraction, so it goes through as_percent.
        score = _number(lead_data.get("score"))
        if score is None:
            score = _number(lead_data.get("lead_score"))
        if score is None:
            score = as_percent(lead_data.get("icp_score"))
        stage = lead_data.get("stage")
        if not is_filled(stage):
            stage = lead_data.get("lifecycle_stage")
        signals = lead_data.get("signals")
        if isinstance(signals, (str, dict)):
            signals = [signals]
        elif not isinstance(signals, (list, tuple)):
            signals = []
        days_inactive = _number(lead_data.get("days_inactive"))

        all_rules = self.action_rules + self.custom_rules

        for rule in all_rules:
            if self._evaluate_condition(rule["condition"], lead_data, score, stage, signals, days_inactive):
                recommendations.append({
                    "action": rule["action"],
                    "priority": rule["priority"],
                    "reasoning": rule["reasoning"],
                    "channel": rule["channel"],
                    "rule_id": rule["id"],
                })

        # Sort by priority
        priority_order = {"urgent": 0, "high": 1, "medium": 2, "low": 3}
        recommendations.sort(key=lambda x: priority_order.get(x["priority"], 4))

        # Record
        if recommendations:
            self.action_history.append({
                "lead": lead_data.get("name", lead_data.get("email", "unknown")),
                "recommendations": len(recommendations),
                "top_action": recommendations[0]["action"],
                "timestamp": datetime.now().isoformat(),
            })

        return recommendations[:5]  # Top 5

    def add_custom_rule(self, rule_id: str, condition: dict, action: str,
                        priority: str = "medium", reasoning: str = "",
                        channel: str = "email") -> dict:
        """Add a custom action rule."""
        rule = {
            "id": rule_id,
            "condition": condition,
            "action": action,
            "priority": priority,
            "reasoning": reasoning,
            "channel": channel,
        }
        self.custom_rules.append(rule)
        return rule

    def get_rules(self) -> list[dict]:
        return self.action_rules + self.custom_rules

    def get_history(self, limit: int = 50) -> list[dict]:
        return self.action_history[-limit:]

    def get_stats(self) -> dict:
        return {
            "total_rules": len(self.action_rules) + len(self.custom_rules),
            "default_rules": len(self.action_rules),
            "custom_rules": len(self.custom_rules),
            "total_recommendations": len(self.action_history),
        }

    def _evaluate_condition(self, condition: dict, lead_data: dict,
                            score: float, stage: str, signals: list,
                            days_inactive: int) -> bool:
        """Evaluate if a rule condition matches.

        Every key in the condition must hold. An empty condition, a key this
        engine does not know, or a key whose data is missing never matches.
        """
        if not isinstance(condition, dict) or not condition:
            return False
        if any(key not in _KNOWN_CONDITIONS for key in condition):
            return False

        # Score threshold
        if "score_min" in condition:
            if score is None or score < condition["score_min"]:
                return False

        # Stage match (long and short labels are the same stage)
        if "stage" in condition and _stage_key(condition["stage"]) != _stage_key(stage):
            return False

        # Signal presence, and how recent it is when the rule asks
        if "signal" in condition:
            wanted = str(condition["signal"])
            matching = [s for s in signals
                        if (text(s.get("type")) if isinstance(s, dict) else text(s)) == wanted]
            if not matching:
                return False
            if "recency_hours" in condition:
                # A signal with no time on it is taken as seen now
                ages = [_signal_age_hours(s) for s in matching]
                if not any(age is None or 0 <= age <= condition["recency_hours"] for age in ages):
                    return False
        elif "recency_hours" in condition:
            return False  # recency only has a meaning next to a signal

        # Days inactive
        if "days_inactive_min" in condition:
            if days_inactive is None or days_inactive < condition["days_inactive_min"]:
                return False

        # Account contacts
        if "account_contacts_min" in condition:
            contacts = _number(lead_data.get("account_contacts"))
            if contacts is None or contacts < condition["account_contacts_min"]:
                return False

        # Industry match
        if "industry_match" in condition and condition["industry_match"]:
            if lead_data.get("industry_match") is not True:
                return False

        # Last action taken with the lead
        if "last_action" in condition:
            if text(lead_data.get("last_action")).lower() != str(condition["last_action"]).lower():
                return False

        # Days since that action: fires once the wait is over
        if "days_since_action" in condition:
            waited = _number(lead_data.get("days_since_action"))
            if waited is None or waited < condition["days_since_action"]:
                return False

        # Days since the deal was closed
        if "days_since_close_min" in condition:
            closed = _number(lead_data.get("days_since_close"))
            if closed is None or closed < condition["days_since_close_min"]:
                return False

        return True
