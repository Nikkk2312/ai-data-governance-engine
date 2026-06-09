"""Technology change detection — track when companies adopt or drop technologies."""

from __future__ import annotations

from datetime import datetime
from collections import defaultdict


class TechChangeDetector:
    """Tracks technology stack changes over time for buying signals."""

    def __init__(self):
        self.tech_history: dict[str, list[dict]] = defaultdict(list)  # company -> snapshots
        self.changes: list[dict] = []
        self.watched_technologies: set[str] = set()

    def record_snapshot(self, company: str, technologies: list[str],
                        source: str = "scan") -> dict:
        """Record a point-in-time technology snapshot for a company."""
        snapshot = {
            "company": company,
            "technologies": sorted(set(t.lower() for t in technologies)),
            "source": source,
            "timestamp": datetime.now().isoformat(),
        }

        previous = self.tech_history[company]
        changes_detected = []

        if previous:
            last = previous[-1]
            prev_set = set(last["technologies"])
            curr_set = set(snapshot["technologies"])

            added = curr_set - prev_set
            removed = prev_set - curr_set

            for tech in added:
                change = {
                    "company": company,
                    "technology": tech,
                    "change_type": "adopted",
                    "timestamp": snapshot["timestamp"],
                    "is_watched": tech in self.watched_technologies,
                }
                changes_detected.append(change)
                self.changes.append(change)

            for tech in removed:
                change = {
                    "company": company,
                    "technology": tech,
                    "change_type": "dropped",
                    "timestamp": snapshot["timestamp"],
                    "is_watched": tech in self.watched_technologies,
                }
                changes_detected.append(change)
                self.changes.append(change)

        self.tech_history[company].append(snapshot)

        return {
            "company": company,
            "technologies_count": len(snapshot["technologies"]),
            "changes_detected": len(changes_detected),
            "changes": changes_detected,
        }

    def watch_technology(self, technology: str) -> dict:
        """Add a technology to the watch list for alerts."""
        self.watched_technologies.add(technology.lower())
        return {"watched": sorted(self.watched_technologies)}

    def unwatch_technology(self, technology: str) -> dict:
        """Remove a technology from the watch list."""
        self.watched_technologies.discard(technology.lower())
        return {"watched": sorted(self.watched_technologies)}

    def get_company_history(self, company: str) -> list[dict]:
        """Get full tech history for a company."""
        return self.tech_history.get(company, [])

    def get_recent_changes(self, limit: int = 50, change_type: str = None,
                           watched_only: bool = False) -> list[dict]:
        """Get recent technology changes."""
        changes = self.changes
        if change_type:
            changes = [c for c in changes if c["change_type"] == change_type]
        if watched_only:
            changes = [c for c in changes if c["is_watched"]]
        return changes[-limit:]

    def get_adopters(self, technology: str) -> list[dict]:
        """Get companies that recently adopted a specific technology."""
        tech = technology.lower()
        return [c for c in self.changes
                if c["technology"] == tech and c["change_type"] == "adopted"]

    def get_churners(self, technology: str) -> list[dict]:
        """Get companies that recently dropped a specific technology."""
        tech = technology.lower()
        return [c for c in self.changes
                if c["technology"] == tech and c["change_type"] == "dropped"]

    def get_signals(self) -> list[dict]:
        """Get buying signals from tech changes (adopt competitor = potential buyer)."""
        signals = []
        for change in self.changes:
            if change["is_watched"]:
                signal_strength = 1.0 if change["change_type"] == "adopted" else 0.7
                signals.append({
                    "company": change["company"],
                    "signal": f"{change['change_type']}_{change['technology']}",
                    "strength": signal_strength,
                    "timestamp": change["timestamp"],
                })
        return signals

    def get_stats(self) -> dict:
        return {
            "companies_tracked": len(self.tech_history),
            "total_changes": len(self.changes),
            "adoptions": sum(1 for c in self.changes if c["change_type"] == "adopted"),
            "drops": sum(1 for c in self.changes if c["change_type"] == "dropped"),
            "watched_technologies": len(self.watched_technologies),
            "watched_alerts": sum(1 for c in self.changes if c["is_watched"]),
        }
