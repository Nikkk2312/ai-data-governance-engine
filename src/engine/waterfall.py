"""Waterfall enrichment — sequential multi-provider enrichment with fallback chains."""

from __future__ import annotations

import hashlib
import time
from datetime import datetime
from typing import Callable

import pandas as pd


class EnrichmentProvider:
    """Represents a single enrichment data provider."""

    def __init__(self, name: str, provider_fn: Callable, fields: list[str],
                 cost_per_record: float = 0.0, priority: int = 0,
                 rate_limit: int = 100):
        self.name = name
        self.provider_fn = provider_fn
        self.fields = fields  # Which fields this provider can fill
        self.cost_per_record = cost_per_record
        self.priority = priority  # Lower = tried first
        self.rate_limit = rate_limit
        self.stats = {"calls": 0, "successes": 0, "failures": 0, "total_cost": 0.0}

    def enrich(self, record: dict) -> dict | None:
        """Call the provider to enrich a record. Returns enriched fields or None."""
        self.stats["calls"] += 1
        try:
            result = self.provider_fn(record)
            if result:
                self.stats["successes"] += 1
                self.stats["total_cost"] += self.cost_per_record
                return result
            self.stats["failures"] += 1
            return None
        except Exception:
            self.stats["failures"] += 1
            return None

    @property
    def success_rate(self) -> float:
        return self.stats["successes"] / self.stats["calls"] if self.stats["calls"] > 0 else 0


class WaterfallEngine:
    """Orchestrates multi-provider enrichment with fallback logic.

    For each field, tries providers in priority order until the field is filled.
    Supports cost tracking, rate limiting, and per-field provider preferences.
    """

    def __init__(self):
        self.providers: list[EnrichmentProvider] = []
        self.field_priority: dict[str, list[str]] = {}  # field -> ordered provider names
        self.enrichment_log: list[dict] = []

    def add_provider(self, provider: EnrichmentProvider):
        """Register an enrichment provider."""
        self.providers.append(provider)
        self.providers.sort(key=lambda p: p.priority)

    def set_field_priority(self, field: str, provider_names: list[str]):
        """Set the provider priority order for a specific field."""
        self.field_priority[field] = provider_names

    def _get_providers_for_field(self, field: str) -> list[EnrichmentProvider]:
        """Get providers that can fill a given field, in priority order."""
        if field in self.field_priority:
            ordered = []
            for name in self.field_priority[field]:
                provider = next((p for p in self.providers if p.name == name), None)
                if provider:
                    ordered.append(provider)
            return ordered
        # Default: all providers that support this field, by priority
        return [p for p in self.providers if field in p.fields]

    def enrich_record(self, record: dict, target_fields: list[str] = None) -> dict:
        """Enrich a single record using waterfall logic.

        Tries providers in order for each missing field until filled.
        Returns the enriched record with metadata.
        """
        enriched = dict(record)
        metadata = {
            "enriched_at": datetime.now().isoformat(),
            "providers_used": [],
            "fields_filled": [],
            "fields_unfilled": [],
            "total_cost": 0.0,
            "attempts": 0,
        }

        # Determine which fields need filling
        if target_fields is None:
            all_fields = set()
            for p in self.providers:
                all_fields.update(p.fields)
            target_fields = list(all_fields)

        for field in target_fields:
            # Skip if already has a value
            current_val = enriched.get(field)
            if current_val and str(current_val).strip():
                continue

            # Try providers in order
            providers = self._get_providers_for_field(field)
            for provider in providers:
                metadata["attempts"] += 1
                result = provider.enrich(enriched)
                if result and field in result and result[field]:
                    enriched[field] = result[field]
                    # Also fill any other fields returned by this provider
                    for k, v in result.items():
                        if v and not enriched.get(k):
                            enriched[k] = v
                            metadata["fields_filled"].append(f"{k} (via {provider.name})")
                    metadata["providers_used"].append(provider.name)
                    metadata["fields_filled"].append(f"{field} (via {provider.name})")
                    metadata["total_cost"] += provider.cost_per_record
                    break
            else:
                metadata["fields_unfilled"].append(field)

        # Deduplicate
        metadata["providers_used"] = list(set(metadata["providers_used"]))

        self.enrichment_log.append({
            "record_id": record.get("email", record.get("domain", "unknown")),
            "timestamp": metadata["enriched_at"],
            "fields_filled": len(metadata["fields_filled"]),
            "fields_unfilled": len(metadata["fields_unfilled"]),
            "cost": metadata["total_cost"],
        })

        enriched["_waterfall_metadata"] = metadata
        return enriched

    def enrich_dataframe(self, df: pd.DataFrame, target_fields: list[str] = None,
                         max_records: int = None) -> tuple[pd.DataFrame, dict]:
        """Enrich an entire DataFrame using waterfall logic."""
        records = df.to_dict(orient="records")
        if max_records:
            records = records[:max_records]

        enriched_records = []
        total_cost = 0.0
        total_filled = 0
        total_unfilled = 0

        for record in records:
            result = self.enrich_record(record, target_fields)
            meta = result.pop("_waterfall_metadata", {})
            enriched_records.append(result)
            total_cost += meta.get("total_cost", 0)
            total_filled += len(meta.get("fields_filled", []))
            total_unfilled += len(meta.get("fields_unfilled", []))

        enriched_df = pd.DataFrame(enriched_records)
        summary = {
            "records_processed": len(records),
            "total_fields_filled": total_filled,
            "total_fields_unfilled": total_unfilled,
            "total_cost": round(total_cost, 4),
            "provider_stats": {p.name: p.stats for p in self.providers},
        }

        return enriched_df, summary

    def get_provider_stats(self) -> list[dict]:
        """Get performance statistics for all providers."""
        return [
            {
                "name": p.name,
                "fields": p.fields,
                "calls": p.stats["calls"],
                "successes": p.stats["successes"],
                "failures": p.stats["failures"],
                "success_rate": round(p.success_rate, 3),
                "total_cost": round(p.stats["total_cost"], 4),
                "cost_per_record": p.cost_per_record,
            }
            for p in self.providers
        ]

    def get_enrichment_log(self, limit: int = 50) -> list[dict]:
        """Get recent enrichment activity log."""
        return self.enrichment_log[-limit:]


# Built-in free providers

def _wikidata_provider(record: dict) -> dict | None:
    """Free provider: Wikidata (already integrated in enrich.py)."""
    # This is a stub — actual logic lives in enrich.py
    # The waterfall engine will call the real enrichment function
    return None


def _dns_provider(record: dict) -> dict | None:
    """Free provider: DNS/MX checks for email validation."""
    return None


def _website_provider(record: dict) -> dict | None:
    """Free provider: Website scraping for company info."""
    return None


def create_default_waterfall() -> WaterfallEngine:
    """Create a waterfall engine with built-in free providers."""
    engine = WaterfallEngine()

    # Free tier providers
    engine.add_provider(EnrichmentProvider(
        name="dns_lookup",
        provider_fn=_dns_provider,
        fields=["email_valid", "mx_exists", "domain_alive"],
        cost_per_record=0.0,
        priority=1,
    ))

    engine.add_provider(EnrichmentProvider(
        name="website_scrape",
        provider_fn=_website_provider,
        fields=["company_description", "tech_stack", "industry"],
        cost_per_record=0.0,
        priority=2,
    ))

    engine.add_provider(EnrichmentProvider(
        name="wikidata",
        provider_fn=_wikidata_provider,
        fields=["employee_count", "revenue", "founded_year", "headquarters"],
        cost_per_record=0.0,
        priority=3,
    ))

    return engine


def track_enrichment_credits(providers_used: list[dict]) -> dict:
    """Track enrichment credit usage across providers."""
    summary = {
        "total_credits_used": 0,
        "cost_breakdown": {},
        "records_by_provider": {},
    }

    for usage in providers_used:
        provider = usage.get("provider", "unknown")
        credits = usage.get("credits", 0)
        cost = usage.get("cost", 0.0)

        summary["total_credits_used"] += credits
        if provider not in summary["cost_breakdown"]:
            summary["cost_breakdown"][provider] = {"credits": 0, "cost": 0.0, "records": 0}
        summary["cost_breakdown"][provider]["credits"] += credits
        summary["cost_breakdown"][provider]["cost"] += cost
        summary["cost_breakdown"][provider]["records"] += 1

    return summary
