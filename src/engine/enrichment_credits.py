"""Enrichment credit/cost tracking — track spend per record per provider."""

from __future__ import annotations

from datetime import datetime
from collections import defaultdict


class EnrichmentCreditTracker:
    """Tracks enrichment credits consumed per provider per record."""

    def __init__(self, budget_limit: float = 1000.0):
        self.budget_limit = budget_limit
        self.transactions: list[dict] = []
        self.provider_costs: dict[str, float] = {
            "dns_lookup": 0.0,
            "website_parse": 0.0,
            "wikidata": 0.0,
            "tech_detect": 0.0,
            "clearbit": 0.10,
            "apollo": 0.05,
            "zoominfo": 0.15,
            "lusha": 0.08,
            "hunter": 0.03,
            "abstract_api": 0.02,
            "zerobounce": 0.01,
            "builtwith": 0.12,
            "custom": 0.05,
        }
        self.total_spent: float = 0.0
        self.by_provider: dict[str, dict] = defaultdict(lambda: {"credits": 0, "cost": 0.0, "records": 0})

    def record_usage(self, provider: str, records: int = 1, fields_enriched: int = 1,
                     cost_override: float = None) -> dict:
        """Record enrichment credit usage."""
        cost = cost_override if cost_override is not None else self.provider_costs.get(provider, 0.05) * records

        transaction = {
            "provider": provider,
            "records": records,
            "fields_enriched": fields_enriched,
            "cost": round(cost, 4),
            "timestamp": datetime.now().isoformat(),
        }
        self.transactions.append(transaction)

        self.total_spent += cost
        self.by_provider[provider]["credits"] += records
        self.by_provider[provider]["cost"] += cost
        self.by_provider[provider]["records"] += records

        return {
            "recorded": True,
            "cost": round(cost, 4),
            "total_spent": round(self.total_spent, 2),
            "budget_remaining": round(self.budget_limit - self.total_spent, 2),
            "budget_used_pct": round(self.total_spent / self.budget_limit * 100, 1) if self.budget_limit > 0 else 0,
        }

    def check_budget(self, provider: str, records: int = 1) -> dict:
        """Check if budget allows an enrichment operation."""
        estimated_cost = self.provider_costs.get(provider, 0.05) * records
        remaining = self.budget_limit - self.total_spent
        allowed = remaining >= estimated_cost

        return {
            "allowed": allowed,
            "estimated_cost": round(estimated_cost, 4),
            "budget_remaining": round(remaining, 2),
            "provider": provider,
            "records_requested": records,
        }

    def get_summary(self) -> dict:
        """Get credit usage summary."""
        return {
            "total_spent": round(self.total_spent, 2),
            "budget_limit": self.budget_limit,
            "budget_remaining": round(self.budget_limit - self.total_spent, 2),
            "budget_used_pct": round(self.total_spent / self.budget_limit * 100, 1) if self.budget_limit > 0 else 0,
            "total_transactions": len(self.transactions),
            "total_records_enriched": sum(t["records"] for t in self.transactions),
            "by_provider": dict(self.by_provider),
            "provider_costs": self.provider_costs,
        }

    def get_cost_per_record(self) -> dict:
        """Get average cost per record by provider."""
        result = {}
        for provider, data in self.by_provider.items():
            if data["records"] > 0:
                result[provider] = round(data["cost"] / data["records"], 4)
        return result

    def set_budget(self, limit: float):
        self.budget_limit = limit

    def set_provider_cost(self, provider: str, cost_per_record: float):
        self.provider_costs[provider] = cost_per_record

    def get_recent_transactions(self, limit: int = 50) -> list[dict]:
        return self.transactions[-limit:]
