"""Speed-to-lead optimization — instant routing of high-fit leads with priority queues."""

from __future__ import annotations

from datetime import datetime
from collections import deque

import pandas as pd


class LeadPriority:
    """Priority classification for a lead."""

    def __init__(self, record_id: int, score: float, tier: str, assigned_to: str = None):
        self.record_id = record_id
        self.score = score
        self.tier = tier  # critical, high, medium, low
        self.assigned_to = assigned_to
        self.created_at = datetime.now().isoformat()
        self.response_time_target_minutes: int = self._get_target(tier)
        self.responded: bool = False
        self.response_at: str | None = None

    def _get_target(self, tier: str) -> int:
        targets = {"critical": 5, "high": 15, "medium": 60, "low": 240}
        return targets.get(tier, 240)

    def to_dict(self) -> dict:
        return {
            "record_id": self.record_id,
            "score": self.score,
            "tier": self.tier,
            "assigned_to": self.assigned_to,
            "response_target_minutes": self.response_time_target_minutes,
            "responded": self.responded,
            "created_at": self.created_at,
        }


class SpeedToLeadEngine:
    """Manages lead priority queues and response time optimization."""

    def __init__(self):
        self.queues: dict[str, deque] = {
            "critical": deque(maxlen=100),
            "high": deque(maxlen=500),
            "medium": deque(maxlen=1000),
            "low": deque(maxlen=2000),
        }
        self.response_log: list[dict] = []
        self.reps: list[str] = []
        self.rep_loads: dict[str, int] = {}

        # Scoring thresholds for priority
        self.thresholds = {
            "critical": 90,
            "high": 70,
            "medium": 50,
            "low": 0,
        }

    def configure_reps(self, reps: list[str]):
        """Configure available sales reps for assignment."""
        self.reps = reps
        for rep in reps:
            if rep not in self.rep_loads:
                self.rep_loads[rep] = 0

    def prioritize_leads(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        """Prioritize and queue all leads in the DataFrame."""
        df = df.copy()
        score_col = self._find_score_col(df)

        priorities = []
        tiers = []
        assignments = []
        targets = []

        for idx, row in df.iterrows():
            score = 50.0
            if score_col:
                try:
                    score = float(row.get(score_col, 50))
                except (ValueError, TypeError):
                    score = 50.0

            tier = self._classify_tier(score)
            assigned = self._assign_rep(tier)

            priority = LeadPriority(int(idx), score, tier, assigned)
            self.queues[tier].append(priority)

            priorities.append(score)
            tiers.append(tier)
            assignments.append(assigned)
            targets.append(priority.response_time_target_minutes)

        df["lead_priority_tier"] = tiers
        df["speed_to_lead_target_min"] = targets
        df["priority_assigned_to"] = assignments

        # Stats
        tier_counts = pd.Series(tiers).value_counts().to_dict()

        report = {
            "total_leads": len(df),
            "tier_distribution": tier_counts,
            "critical_leads": tier_counts.get("critical", 0),
            "avg_response_target_min": round(sum(targets) / len(targets), 1) if targets else 0,
            "reps_available": len(self.reps),
        }

        return df, report

    def get_next_lead(self, rep: str = None) -> dict | None:
        """Get the next highest-priority lead for a rep."""
        for tier in ["critical", "high", "medium", "low"]:
            if self.queues[tier]:
                lead = self.queues[tier].popleft()
                if rep:
                    lead.assigned_to = rep
                return lead.to_dict()
        return None

    def mark_responded(self, record_id: int):
        """Mark a lead as responded to."""
        self.response_log.append({
            "record_id": record_id,
            "responded_at": datetime.now().isoformat(),
        })

    def get_queue_status(self) -> dict:
        """Get current queue status."""
        return {
            "queues": {tier: len(q) for tier, q in self.queues.items()},
            "total_queued": sum(len(q) for q in self.queues.values()),
            "rep_loads": self.rep_loads,
            "response_count": len(self.response_log),
        }

    def get_sla_report(self) -> dict:
        """Get SLA compliance report."""
        return {
            "response_targets": {
                "critical": "5 minutes",
                "high": "15 minutes",
                "medium": "1 hour",
                "low": "4 hours",
            },
            "total_leads_processed": sum(len(q) for q in self.queues.values()) + len(self.response_log),
            "responses_logged": len(self.response_log),
            "queue_health": "healthy" if sum(len(q) for q in self.queues.values()) < 100 else "backlogged",
        }

    def _classify_tier(self, score: float) -> str:
        if score >= self.thresholds["critical"]:
            return "critical"
        elif score >= self.thresholds["high"]:
            return "high"
        elif score >= self.thresholds["medium"]:
            return "medium"
        return "low"

    def _assign_rep(self, tier: str) -> str | None:
        """Assign a rep using weighted round-robin (prioritize least loaded)."""
        if not self.reps:
            return None

        # For critical/high, assign to least loaded rep
        if tier in ("critical", "high"):
            rep = min(self.reps, key=lambda r: self.rep_loads.get(r, 0))
        else:
            # Round-robin for medium/low
            rep = self.reps[sum(self.rep_loads.values()) % len(self.reps)]

        self.rep_loads[rep] = self.rep_loads.get(rep, 0) + 1
        return rep

    def _find_score_col(self, df: pd.DataFrame) -> str | None:
        for col in df.columns:
            if "icp_score" in col.lower():
                return col
        for col in df.columns:
            if "score" in col.lower() and "lead_priority" not in col.lower():
                return col
        return None
