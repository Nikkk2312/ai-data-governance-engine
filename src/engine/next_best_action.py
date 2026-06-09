"""Next best action engine — AI-generated recommendations for sales reps."""

from __future__ import annotations

from datetime import datetime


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
                "reasoning": "High-scoring MQL — immediate outreach maximizes conversion",
                "channel": "phone",
            },
            {
                "id": "pricing_page_followup",
                "condition": {"signal": "pricing_page_visit", "recency_hours": 24},
                "action": "Send pricing-focused email",
                "priority": "high",
                "reasoning": "Visited pricing page in last 24h — strong buying intent",
                "channel": "email",
            },
            {
                "id": "champion_change",
                "condition": {"signal": "champion_job_change"},
                "action": "Send congratulations + re-engage",
                "priority": "high",
                "reasoning": "Previous champion moved — warm intro opportunity at new company",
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
                "reasoning": "SQL gone cold — nurture to stay top of mind",
                "channel": "email_sequence",
            },
            {
                "id": "multi_thread",
                "condition": {"account_contacts_min": 3, "score_min": 60},
                "action": "Multi-thread into additional stakeholders",
                "priority": "medium",
                "reasoning": "Multiple contacts engaged — build buying committee coverage",
                "channel": "multi_channel",
            },
            {
                "id": "case_study_share",
                "condition": {"industry_match": True, "stage": "consideration"},
                "action": "Share relevant case study",
                "priority": "medium",
                "reasoning": "Industry-matched prospect in consideration — social proof accelerates",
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
                "reasoning": "90+ days since loss — circumstances may have changed",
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

        score = lead_data.get("score", lead_data.get("lead_score", 0))
        stage = lead_data.get("stage", lead_data.get("lifecycle_stage", ""))
        signals = lead_data.get("signals", [])
        days_inactive = lead_data.get("days_inactive", 0)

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
        """Evaluate if a rule condition matches."""
        # Score threshold
        if "score_min" in condition and score < condition["score_min"]:
            return False

        # Stage match
        if "stage" in condition and condition["stage"] != stage.lower():
            return False

        # Signal presence
        if "signal" in condition:
            signal_types = [s.get("type", s) if isinstance(s, dict) else s for s in signals]
            if condition["signal"] not in signal_types:
                return False

        # Days inactive
        if "days_inactive_min" in condition and days_inactive < condition["days_inactive_min"]:
            return False

        # Account contacts
        if "account_contacts_min" in condition:
            contacts = lead_data.get("account_contacts", 1)
            if contacts < condition["account_contacts_min"]:
                return False

        # Industry match
        if "industry_match" in condition and condition["industry_match"]:
            if not lead_data.get("industry_match", False):
                return False

        return True
