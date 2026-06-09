"""Scheduled recurring enrichment — cron-like configuration for automated data refresh."""

from __future__ import annotations

import hashlib
from datetime import datetime, timedelta


class ScheduleConfig:
    """Defines a recurring enrichment/refresh schedule."""

    INTERVALS = {
        "hourly": timedelta(hours=1),
        "daily": timedelta(days=1),
        "weekly": timedelta(weeks=1),
        "monthly": timedelta(days=30),
        "quarterly": timedelta(days=90),
    }

    def __init__(self, name: str, interval: str = "daily", stages: list[str] = None,
                 enabled: bool = True):
        self.id = hashlib.md5(f"{name}-{datetime.now().isoformat()}".encode()).hexdigest()[:10]
        self.name = name
        self.interval = interval
        self.stages = stages or ["normalize", "validate", "enrich", "score"]
        self.enabled = enabled
        self.created_at = datetime.now().isoformat()
        self.last_run: str | None = None
        self.next_run: str | None = None
        self.run_count: int = 0
        self.last_status: str | None = None
        self._compute_next_run()

    def _compute_next_run(self):
        """Compute the next scheduled run time."""
        base = datetime.fromisoformat(self.last_run) if self.last_run else datetime.now()
        delta = self.INTERVALS.get(self.interval, timedelta(days=1))
        self.next_run = (base + delta).isoformat()

    def should_run(self) -> bool:
        """Check if schedule should trigger now."""
        if not self.enabled:
            return False
        if not self.next_run:
            return True
        return datetime.now() >= datetime.fromisoformat(self.next_run)

    def mark_completed(self, status: str = "success"):
        """Mark the current run as completed."""
        self.last_run = datetime.now().isoformat()
        self.last_status = status
        self.run_count += 1
        self._compute_next_run()

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "interval": self.interval,
            "stages": self.stages,
            "enabled": self.enabled,
            "created_at": self.created_at,
            "last_run": self.last_run,
            "next_run": self.next_run,
            "run_count": self.run_count,
            "last_status": self.last_status,
        }


class SchedulerManager:
    """Manages multiple enrichment schedules."""

    def __init__(self):
        self.schedules: dict[str, ScheduleConfig] = {}

    def add_schedule(self, name: str, interval: str = "daily",
                     stages: list[str] = None) -> ScheduleConfig:
        """Create a new schedule."""
        schedule = ScheduleConfig(name, interval, stages)
        self.schedules[schedule.id] = schedule
        return schedule

    def remove_schedule(self, schedule_id: str) -> bool:
        """Remove a schedule."""
        if schedule_id in self.schedules:
            del self.schedules[schedule_id]
            return True
        return False

    def enable(self, schedule_id: str) -> bool:
        if schedule_id in self.schedules:
            self.schedules[schedule_id].enabled = True
            return True
        return False

    def disable(self, schedule_id: str) -> bool:
        if schedule_id in self.schedules:
            self.schedules[schedule_id].enabled = False
            return True
        return False

    def get_due_schedules(self) -> list[ScheduleConfig]:
        """Get all schedules that are due to run now."""
        return [s for s in self.schedules.values() if s.should_run()]

    def list_schedules(self) -> list[dict]:
        """List all schedules."""
        return [s.to_dict() for s in self.schedules.values()]

    def get_stats(self) -> dict:
        """Get scheduler statistics."""
        return {
            "total_schedules": len(self.schedules),
            "enabled": sum(1 for s in self.schedules.values() if s.enabled),
            "disabled": sum(1 for s in self.schedules.values() if not s.enabled),
            "total_runs": sum(s.run_count for s in self.schedules.values()),
            "due_now": len(self.get_due_schedules()),
        }
