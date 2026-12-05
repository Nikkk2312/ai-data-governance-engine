"""Waterfall enrichment: try providers one after another until a field is filled.

The engine itself is real. The three built-in providers are placeholders: no
data source is connected to them and they make no network call, so the default
waterfall fills nothing and says so in its summary. Register a provider of your
own with ``WaterfallEngine.add_provider`` to fill fields.
"""

from __future__ import annotations

import time
from datetime import datetime
from typing import Callable

import pandas as pd

from engine.columns import is_filled

NOT_CONFIGURED_NOTE = (
    "No provider configured. Nothing was looked up and no field was filled. "
    "The built-in providers are placeholders that are not connected to any data source."
)


class EnrichmentProvider:
    """Represents a single enrichment data provider.

    ``rate_limit`` is the most calls allowed in any 60 seconds. Calls over the
    limit are skipped and counted under ``stats["rate_limited"]``.
    ``configured=False`` marks a placeholder: it is never called.
    """

    def __init__(self, name: str, provider_fn: Callable, fields: list[str],
                 cost_per_record: float = 0.0, priority: int = 0,
                 rate_limit: int = 100, configured: bool = True):
        self.name = name
        self.provider_fn = provider_fn
        self.fields = fields  # Which fields this provider can fill
        self.cost_per_record = cost_per_record
        self.priority = priority  # Lower = tried first
        self.rate_limit = rate_limit
        self.configured = configured
        self.stats = {"calls": 0, "successes": 0, "failures": 0, "total_cost": 0.0,
                      "rate_limited": 0, "not_configured": 0}
        self._call_times: list[float] = []

    def enrich(self, record: dict) -> dict | None:
        """Call the provider to enrich a record. Returns enriched fields or None.

        The provider is charged once for each call that returns data.
        """
        if not self.configured:
            self.stats["not_configured"] += 1
            return None
        now = time.monotonic()
        self._call_times = [t for t in self._call_times if now - t < 60]
        if self.rate_limit is not None and len(self._call_times) >= self.rate_limit:
            self.stats["rate_limited"] += 1
            return None
        self._call_times.append(now)

        self.stats["calls"] += 1
        try:
            result = self.provider_fn(record)
            if isinstance(result, dict) and result:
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
    Each provider is called at most once per record, costs are tracked per
    provider, and a per-field provider order can be set.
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
            all_fields = []
            for p in self.providers:
                all_fields.extend(f for f in p.fields if f not in all_fields)
            target_fields = all_fields

        # One call per provider per record. The answer is kept and reused for
        # every field that provider can fill, so the provider is charged once.
        answers: dict[str, dict | None] = {}

        def ask(provider: EnrichmentProvider) -> dict | None:
            if provider.name not in answers:
                metadata["attempts"] += 1
                answers[provider.name] = provider.enrich(dict(enriched))
                if answers[provider.name]:
                    metadata["total_cost"] += provider.cost_per_record
            return answers[provider.name]

        for field in target_fields:
            # Skip if already has a value (NaN and blank text count as empty)
            if is_filled(enriched.get(field)):
                continue

            # Try providers in order
            for provider in self._get_providers_for_field(field):
                result = ask(provider)
                if result and is_filled(result.get(field)):
                    enriched[field] = result[field]
                    metadata["fields_filled"].append(f"{field} (via {provider.name})")
                    # Also fill any other empty fields returned by this provider
                    for k, v in result.items():
                        if k != field and is_filled(v) and not is_filled(enriched.get(k)):
                            enriched[k] = v
                            metadata["fields_filled"].append(f"{k} (via {provider.name})")
                    if provider.name not in metadata["providers_used"]:
                        metadata["providers_used"].append(provider.name)
                    break
            else:
                metadata["fields_unfilled"].append(field)

        record_id = next((record[k] for k in ("email", "domain") if is_filled(record.get(k))), "unknown")
        self.enrichment_log.append({
            "record_id": record_id,
            "timestamp": metadata["enriched_at"],
            "fields_filled": len(metadata["fields_filled"]),
            "fields_unfilled": len(metadata["fields_unfilled"]),
            "cost": metadata["total_cost"],
        })

        enriched["_waterfall_metadata"] = metadata
        return enriched

    def enrich_dataframe(self, df: pd.DataFrame, target_fields: list[str] = None,
                         max_records: int = None) -> tuple[pd.DataFrame, dict]:
        """Enrich an entire DataFrame using waterfall logic.

        ``max_records`` limits how many rows are sent to providers. Every row
        is returned either way, with the index unchanged.
        """
        enriched_df = df.copy()
        limit = len(df) if not max_records else min(int(max_records), len(df))

        total_cost = 0.0
        total_filled = 0
        total_unfilled = 0

        for position in range(limit):
            record = df.iloc[position].to_dict()
            result = self.enrich_record(record, target_fields)
            meta = result.pop("_waterfall_metadata", {})
            total_cost += meta.get("total_cost", 0)
            total_filled += len(meta.get("fields_filled", []))
            total_unfilled += len(meta.get("fields_unfilled", []))

            for key, value in result.items():
                if key in record and not is_filled(value):
                    continue
                if key in record and is_filled(record[key]):
                    continue  # never overwrite a value that was already there
                if key not in enriched_df.columns:
                    enriched_df[key] = pd.Series([None] * len(enriched_df), index=enriched_df.index, dtype=object)
                elif not pd.api.types.is_object_dtype(enriched_df[key].dtype):
                    enriched_df[key] = enriched_df[key].astype(object)
                enriched_df.iat[position, enriched_df.columns.get_loc(key)] = value

        configured = [p for p in self.providers if p.configured]
        summary = {
            "records_processed": limit,
            "records_total": len(df),
            "total_fields_filled": total_filled,
            "total_fields_unfilled": total_unfilled,
            "total_cost": round(total_cost, 4),
            "provider_stats": {p.name: p.stats for p in self.providers},
            "providers_configured": len(configured),
            "simulated": not configured,
        }
        if not configured:
            summary["note"] = NOT_CONFIGURED_NOTE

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
                "rate_limited": p.stats.get("rate_limited", 0),
                "configured": p.configured,
                "status": "ready" if p.configured else "not_configured",
            }
            for p in self.providers
        ]

    def get_enrichment_log(self, limit: int = 50) -> list[dict]:
        """Get recent enrichment activity log."""
        return self.enrichment_log[-limit:]


# Built-in placeholder providers. They name the kinds of source a waterfall
# usually has, but none of them is connected to anything and none makes a
# network call. They are registered with configured=False, so the engine
# reports them as "not_configured" instead of as lookups that found nothing.

def _wikidata_provider(record: dict) -> dict | None:
    """Placeholder for a company facts source. Not connected: always returns None."""
    return None


def _dns_provider(record: dict) -> dict | None:
    """Placeholder for a DNS and mail server check. Not connected: always returns None."""
    return None


def _website_provider(record: dict) -> dict | None:
    """Placeholder for a company website reader. Not connected: always returns None."""
    return None


def create_default_waterfall() -> WaterfallEngine:
    """Create a waterfall engine with the three built-in placeholder providers.

    None of them is configured, so this engine fills no field until a real
    provider is added with ``add_provider``.
    """
    engine = WaterfallEngine()

    engine.add_provider(EnrichmentProvider(
        name="dns_lookup",
        provider_fn=_dns_provider,
        fields=["email_valid", "mx_exists", "domain_alive"],
        cost_per_record=0.0,
        priority=1,
        configured=False,
    ))

    engine.add_provider(EnrichmentProvider(
        name="website_scrape",
        provider_fn=_website_provider,
        fields=["company_description", "tech_stack", "industry"],
        cost_per_record=0.0,
        priority=2,
        configured=False,
    ))

    engine.add_provider(EnrichmentProvider(
        name="wikidata",
        provider_fn=_wikidata_provider,
        fields=["employee_count", "revenue", "founded_year", "headquarters"],
        cost_per_record=0.0,
        priority=3,
        configured=False,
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
