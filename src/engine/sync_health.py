"""Sync health dashboard: status, error counts and freshness of the sync events a caller reports.

Nothing here talks to a CRM or any other system. A caller reports each sync
with ``record_sync`` and the dashboard is built from those reports.
"""

from __future__ import annotations

from datetime import datetime
from collections import deque

import pandas as pd


def _count(value) -> int:
    """A reported count as a whole number. Missing, non-numeric or negative values count as 0."""
    if value is None or isinstance(value, bool):
        return 0
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0
    if number != number or number < 0:
        return 0
    return int(number)


class SyncEvent:
    """A single sync event (import, export, or refresh)."""

    def __init__(self, source: str, direction: str, records: int,
                 status: str = "success", errors: int = 0):
        self.source = source  # csv, hubspot, salesforce, api, etc.
        self.direction = direction  # inbound, outbound, bidirectional
        self.records = records
        self.status = status  # success, partial, failed
        self.errors = errors
        self.timestamp = datetime.now().isoformat()
        self.duration_ms: int | None = None
        self.error_details: list[str] = []

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "direction": self.direction,
            "records": self.records,
            "status": self.status,
            "errors": self.errors,
            "timestamp": self.timestamp,
            "duration_ms": self.duration_ms,
        }


class SyncHealthMonitor:
    """Monitors sync health across all data sources."""

    def __init__(self):
        self.events: deque = deque(maxlen=1000)
        self.sources: dict[str, dict] = {}
        self.error_log: list[dict] = []

    def record_sync(self, source: str, direction: str, records: int,
                    status: str = "success", errors: int = 0,
                    duration_ms: int = None) -> SyncEvent:
        """Record a sync event."""
        records = _count(records)
        errors = _count(errors)
        event = SyncEvent(source, direction, records, status, errors)
        event.duration_ms = duration_ms
        self.events.append(event)

        # Update source status
        if source not in self.sources:
            self.sources[source] = {
                "first_sync": event.timestamp,
                "last_sync": event.timestamp,
                "total_syncs": 0,
                "total_records": 0,
                "total_errors": 0,
                "status": "healthy",
            }

        self.sources[source]["last_sync"] = event.timestamp
        self.sources[source]["total_syncs"] += 1
        self.sources[source]["total_records"] += records
        self.sources[source]["total_errors"] += errors

        # Update health status
        if status == "failed":
            self.sources[source]["status"] = "unhealthy"
        elif errors > 0:
            self.sources[source]["status"] = "degraded"
        else:
            self.sources[source]["status"] = "healthy"

        if errors > 0:
            self.error_log.append({
                "source": source,
                "errors": errors,
                "timestamp": event.timestamp,
                "status": status,
            })

        return event

    def get_dashboard(self) -> dict:
        """Get full sync health dashboard."""
        recent_events = [e.to_dict() for e in list(self.events)[-20:]]
        recent_events.reverse()

        # Overall health
        total_sources = len(self.sources)
        healthy = sum(1 for s in self.sources.values() if s["status"] == "healthy")
        degraded = sum(1 for s in self.sources.values() if s["status"] == "degraded")
        unhealthy = sum(1 for s in self.sources.values() if s["status"] == "unhealthy")

        overall_status = "healthy"
        if unhealthy > 0:
            overall_status = "unhealthy"
        elif degraded > 0:
            overall_status = "degraded"

        return {
            "overall_status": overall_status,
            "sources": {
                "total": total_sources,
                "healthy": healthy,
                "degraded": degraded,
                "unhealthy": unhealthy,
            },
            "source_details": self.sources,
            "recent_events": recent_events,
            "total_records_synced": sum(s["total_records"] for s in self.sources.values()),
            "total_errors": sum(s["total_errors"] for s in self.sources.values()),
            "error_rate": self._compute_error_rate(),
        }

    def get_source_health(self, source: str) -> dict:
        """Get health details for a specific source."""
        if source not in self.sources:
            return {"error": f"Source '{source}' not found"}

        source_events = [e.to_dict() for e in self.events if e.source == source][-10:]
        return {
            "source": source,
            "status": self.sources[source],
            "recent_events": source_events,
        }

    def check_freshness(self) -> dict:
        """Check data freshness across all sources."""
        now = datetime.now()
        stale_sources = []

        for source, info in self.sources.items():
            last_sync = datetime.fromisoformat(info["last_sync"])
            hours_ago = (now - last_sync).total_seconds() / 3600

            freshness = "fresh" if hours_ago < 1 else "recent" if hours_ago < 24 else "stale"
            if freshness == "stale":
                stale_sources.append({"source": source, "hours_since_sync": round(hours_ago, 1)})

        return {
            "total_sources": len(self.sources),
            "stale_sources": stale_sources,
            "all_fresh": len(stale_sources) == 0,
        }

    def _compute_error_rate(self) -> float:
        if not self.events:
            return 0.0
        errors = sum(1 for e in self.events if e.status != "success")
        return round(errors / len(self.events), 3)

    def get_stats(self) -> dict:
        return {
            "total_events": len(self.events),
            "total_sources": len(self.sources),
            "total_errors": len(self.error_log),
            "error_rate": self._compute_error_rate(),
        }
