"""Enrichment history — track what was enriched, when, and by which provider."""

from __future__ import annotations

from datetime import datetime
from collections import defaultdict


class EnrichmentHistory:
    """Tracks enrichment operations over time."""

    def __init__(self):
        self.history: list[dict] = []
        self.by_record: dict[str, list[dict]] = defaultdict(list)
        self.by_provider: dict[str, list[dict]] = defaultdict(list)
        self.field_changes: dict[str, int] = defaultdict(int)

    def record_enrichment(self, record_id: str, provider: str,
                          fields_enriched: list[str], fields_before: dict = None,
                          fields_after: dict = None, confidence: float = 1.0) -> dict:
        """Record an enrichment operation."""
        entry = {
            "record_id": record_id,
            "provider": provider,
            "fields_enriched": fields_enriched,
            "fields_before": fields_before or {},
            "fields_after": fields_after or {},
            "confidence": confidence,
            "timestamp": datetime.now().isoformat(),
        }
        self.history.append(entry)
        self.by_record[record_id].append(entry)
        self.by_provider[provider].append(entry)

        for field in fields_enriched:
            self.field_changes[field] += 1

        return entry

    def get_record_history(self, record_id: str) -> list[dict]:
        """Get enrichment history for a specific record."""
        return self.by_record.get(record_id, [])

    def get_provider_history(self, provider: str, limit: int = 50) -> list[dict]:
        """Get enrichment history for a provider."""
        return self.by_provider.get(provider, [])[-limit:]

    def get_recent(self, limit: int = 100) -> list[dict]:
        return self.history[-limit:]

    def get_field_enrichment_counts(self) -> dict:
        """Get how many times each field was enriched."""
        return dict(self.field_changes)

    def get_provider_stats(self) -> dict:
        """Get per-provider enrichment statistics."""
        stats = {}
        for provider, entries in self.by_provider.items():
            total_fields = sum(len(e["fields_enriched"]) for e in entries)
            avg_confidence = sum(e["confidence"] for e in entries) / max(len(entries), 1)
            stats[provider] = {
                "total_enrichments": len(entries),
                "total_fields_enriched": total_fields,
                "avg_confidence": round(avg_confidence, 3),
                "unique_records": len(set(e["record_id"] for e in entries)),
            }
        return stats

    def get_stats(self) -> dict:
        return {
            "total_enrichments": len(self.history),
            "unique_records_enriched": len(self.by_record),
            "providers_used": len(self.by_provider),
            "top_fields": dict(sorted(self.field_changes.items(), key=lambda x: -x[1])[:10]),
            "provider_stats": self.get_provider_stats(),
        }

    def get_enrichment_coverage(self, record_ids: list[str]) -> dict:
        """Check enrichment coverage for a set of records."""
        enriched = sum(1 for rid in record_ids if rid in self.by_record)
        return {
            "total_records": len(record_ids),
            "enriched": enriched,
            "not_enriched": len(record_ids) - enriched,
            "coverage_pct": round(enriched / max(len(record_ids), 1) * 100, 1),
        }
