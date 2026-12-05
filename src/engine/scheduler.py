"""Recurring refresh schedules: stored configuration and due-time bookkeeping.

A schedule records a name, an interval and the stages to run, and works out
when it is next due. Nothing here runs a schedule: there is no timer, loop or
worker. A caller asks ``get_due_schedules``, runs the stages itself and calls
``mark_completed``.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta

NOT_EXECUTED_NOTE = "Schedules are stored and their due times are tracked. Nothing in this module runs them."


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
        self.id = uuid.uuid4().hex[:12]
        self.name = name
        self.interval = interval
        if isinstance(stages, str):
            stages = [stages]
        self.stages = list(stages) if stages else ["normalize", "validate", "enrich", "score"]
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
        delta = self.INTERVALS[self.interval_used()]
        self.next_run = (base + delta).isoformat()

    def interval_used(self) -> str:
        """The interval the due time is computed with: an unknown interval name falls back to daily."""
        return self.interval if isinstance(self.interval, str) and self.interval in self.INTERVALS else "daily"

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
        used = self.interval_used()
        return {
            "id": self.id,
            "name": self.name,
            "interval": self.interval,
            "interval_used": used,
            "interval_note": (
                "" if used == self.interval
                else f"Unknown interval '{self.interval}'. Options: {', '.join(self.INTERVALS)}. Using daily."
            ),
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
            "runs_automatically": False,
            "note": NOT_EXECUTED_NOTE,
        }
