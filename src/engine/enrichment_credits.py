"""Enrichment credit and cost tracking: a ledger of spend per provider.

This is a ledger only. No provider is called and no price is looked up.
The cost of a record comes from a rate the caller sets with
``set_provider_cost`` or from ``cost_override``. The engine's own free
lookups cost nothing. For any other provider with no rate set the cost is
unknown: it is recorded as 0 and marked ``"price_known": False``, so a
made-up price never ends up in the totals.
"""

from __future__ import annotations

import math
from datetime import datetime
from collections import defaultdict

# The engine's own lookups. They are free.
FREE_SOURCES = ("dns_lookup", "website_parse", "wikidata", "tech_detect")

NO_RATE_NOTE = "No rate is set for this provider. Set one with set_provider_cost or pass cost_override."


def _number(value) -> float | None:
    """A finite number, or None when the value cannot be read as one."""
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


class EnrichmentCreditTracker:
    """Tracks enrichment credits consumed per provider per record."""

    def __init__(self, budget_limit: float = 1000.0):
        self.budget_limit = budget_limit
        self.transactions: list[dict] = []
        # Cost per record. Only the free built-in sources start with a rate.
        self.provider_costs: dict[str, float] = {source: 0.0 for source in FREE_SOURCES}
        self.total_spent: float = 0.0
        self.by_provider: dict[str, dict] = defaultdict(
            lambda: {"credits": 0, "cost": 0.0, "records": 0, "unpriced_records": 0}
        )

    def _budget_used_pct(self) -> float:
        return round(self.total_spent / self.budget_limit * 100, 1) if self.budget_limit > 0 else 0

    def record_usage(self, provider: str, records: int = 1, fields_enriched: int = 1,
                     cost_override: float = None) -> dict:
        """Record enrichment credit usage.

        The cost is ``cost_override`` when given, otherwise the provider's
        rate times ``records``. With no rate set the cost is recorded as 0
        and the result says ``"price_known": False``. A record count that
        is not a number of 0 or more is refused with an "error".
        """
        count = _number(records)
        if count is None or count < 0:
            return {"recorded": False, "error": f"records must be a number of 0 or more, got {records!r}"}
        count = int(count) if count == int(count) else count

        price_known = True
        if cost_override is not None:
            cost = _number(cost_override)
            if cost is None or cost < 0:
                return {"recorded": False,
                        "error": f"cost_override must be a number of 0 or more, got {cost_override!r}"}
        elif provider in self.provider_costs:
            cost = self.provider_costs[provider] * count
        else:
            cost = 0.0
            price_known = False

        transaction = {
            "provider": provider,
            "records": count,
            "fields_enriched": fields_enriched,
            "cost": round(cost, 4),
            "price_known": price_known,
            "timestamp": datetime.now().isoformat(),
        }
        self.transactions.append(transaction)

        self.total_spent += cost
        self.by_provider[provider]["credits"] += count
        self.by_provider[provider]["cost"] += cost
        self.by_provider[provider]["records"] += count
        if not price_known:
            self.by_provider[provider]["unpriced_records"] += count

        result = {
            "recorded": True,
            "cost": round(cost, 4),
            "price_known": price_known,
            "total_spent": round(self.total_spent, 2),
            "budget_remaining": round(self.budget_limit - self.total_spent, 2),
            "budget_used_pct": self._budget_used_pct(),
        }
        if not price_known:
            result["note"] = NO_RATE_NOTE
        return result

    def check_budget(self, provider: str, records: int = 1) -> dict:
        """Check if budget allows an enrichment operation.

        With no rate set for the provider the cost cannot be estimated: the
        result has ``"price_known": False`` and ``"allowed"`` only says
        whether any budget is left.
        """
        remaining = self.budget_limit - self.total_spent
        count = _number(records)
        if count is None or count < 0:
            return {
                "allowed": False,
                "estimated_cost": 0.0,
                "budget_remaining": round(remaining, 2),
                "provider": provider,
                "records_requested": records,
                "error": f"records must be a number of 0 or more, got {records!r}",
            }

        price_known = provider in self.provider_costs
        estimated_cost = self.provider_costs[provider] * count if price_known else 0.0
        allowed = remaining >= estimated_cost

        result = {
            "allowed": allowed,
            "estimated_cost": round(estimated_cost, 4),
            "budget_remaining": round(remaining, 2),
            "provider": provider,
            "records_requested": records,
            "price_known": price_known,
        }
        if not price_known:
            result["note"] = NO_RATE_NOTE
        return result

    def get_summary(self) -> dict:
        """Get credit usage summary.

        "unpriced_records" counts records logged for providers with no rate
        set. Their cost is not in "total_spent".
        """
        return {
            "total_spent": round(self.total_spent, 2),
            "budget_limit": self.budget_limit,
            "budget_remaining": round(self.budget_limit - self.total_spent, 2),
            "budget_used_pct": self._budget_used_pct(),
            "total_transactions": len(self.transactions),
            "total_records_enriched": sum(t["records"] for t in self.transactions),
            "unpriced_records": sum(t["records"] for t in self.transactions if not t["price_known"]),
            "by_provider": {provider: dict(data) for provider, data in self.by_provider.items()},
            "provider_costs": dict(self.provider_costs),
        }

    def get_cost_per_record(self) -> dict:
        """Get average cost per record by provider.

        Only records with a known price count. A provider whose records
        were all logged without a rate gets None, not 0.
        """
        result = {}
        for provider, data in self.by_provider.items():
            if data["records"] > 0:
                priced = data["records"] - data["unpriced_records"]
                result[provider] = round(data["cost"] / priced, 4) if priced > 0 else None
        return result

    def set_budget(self, limit: float) -> bool:
        """Set the budget limit. A value that is not a number of 0 or more is ignored (returns False)."""
        number = _number(limit)
        if number is None or number < 0:
            return False
        self.budget_limit = number
        return True

    def set_provider_cost(self, provider: str, cost_per_record: float) -> bool:
        """Set the cost per record for a provider. A value that is not a number of 0 or more is ignored."""
        number = _number(cost_per_record)
        if number is None or number < 0:
            return False
        self.provider_costs[provider] = number
        return True

    def get_recent_transactions(self, limit: int = 50) -> list[dict]:
        return self.transactions[-limit:]
