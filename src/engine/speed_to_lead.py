"""Speed-to-lead: sort leads into priority queues and track response times.

Scores are read as 0 to 100 (``icp_score`` is stored as a fraction and is
scaled up). A lead with no score goes to the "low" tier: no score is made up.
The SLA report is computed from the responses logged with ``mark_responded``.
"""

from __future__ import annotations

from datetime import datetime
from collections import deque

import pandas as pd

from engine.columns import as_percent, is_derived


def _index_label(idx):
    """An index label for a report: whole numbers stay numbers, anything else is kept as text."""
    if isinstance(idx, bool):
        return str(idx)
    try:
        if float(idx) == int(idx):
            return int(idx)
    except (TypeError, ValueError, OverflowError):
        pass
    return str(idx)


class LeadPriority:
    """Priority classification for a lead."""

    def __init__(self, record_id, score: float | None, tier: str, assigned_to: str = None):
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
            "response_at": self.response_at,
        }


class SpeedToLeadEngine:
    """Manages lead priority queues and response time tracking."""

    TIERS = ("critical", "high", "medium", "low")

    def __init__(self):
        # No size limit: a full queue must never push out a waiting lead.
        self.queues: dict[str, deque] = {tier: deque() for tier in self.TIERS}
        self.response_log: list[dict] = []
        self.reps: list[str] = []
        self.rep_loads: dict[str, int] = {}
        self._leads: dict = {}  # record_id -> LeadPriority, for the current run

        # Scoring thresholds for priority
        self.thresholds = {
            "critical": 90,
            "high": 70,
            "medium": 50,
            "low": 0,
        }

    def configure_reps(self, reps: list[str]):
        """Configure available sales reps for assignment."""
        self.reps = list(reps or [])
        for rep in self.reps:
            if rep not in self.rep_loads:
                self.rep_loads[rep] = 0

    def prioritize_leads(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        """Prioritize and queue all leads in the DataFrame.

        Each call rebuilds the queues from the given data, so running it twice
        on the same leads does not queue them twice.
        """
        df = df.copy()
        score_col = self._find_score_col(df)

        for queue in self.queues.values():
            queue.clear()
        self._leads = {}
        self.rep_loads = {rep: 0 for rep in self.reps}

        tiers = []
        assignments = []
        targets = []

        scores = df[score_col].tolist() if score_col else [None] * len(df)
        for idx, raw_score in zip(df.index, scores):
            score = as_percent(raw_score)  # None when the score is missing

            tier = self._classify_tier(score)
            assigned = self._assign_rep(tier)

            priority = LeadPriority(_index_label(idx), score, tier, assigned)
            self.queues[tier].append(priority)
            self._leads[priority.record_id] = priority

            tiers.append(tier)
            assignments.append(assigned)
            targets.append(priority.response_time_target_minutes)

        df["lead_priority_tier"] = pd.Series(tiers, index=df.index, dtype=object)
        df["speed_to_lead_target_min"] = pd.Series(targets, index=df.index)
        df["priority_assigned_to"] = pd.Series(assignments, index=df.index, dtype=object)

        # Stats
        tier_counts = pd.Series(tiers, dtype=object).value_counts().to_dict()

        report = {
            "total_leads": len(df),
            "tier_distribution": tier_counts,
            "critical_leads": tier_counts.get("critical", 0),
            "avg_response_target_min": round(sum(targets) / len(targets), 1) if targets else 0,
            "reps_available": len(self.reps),
            "score_column": score_col,
            "leads_without_score": sum(1 for s in scores if as_percent(s) is None),
        }

        return df, report

    def get_next_lead(self, rep: str = None) -> dict | None:
        """Get the next highest-priority lead for a rep."""
        for tier in self.TIERS:
            if self.queues[tier]:
                lead = self.queues[tier].popleft()
                if rep:
                    lead.assigned_to = rep
                return lead.to_dict()
        return None

    def mark_responded(self, record_id):
        """Mark a lead as responded to and log how long the response took.

        The response time runs from the moment the lead was queued. A record id
        this engine never queued is still logged, with no response time.
        """
        now = datetime.now()
        entry = {"record_id": record_id, "responded_at": now.isoformat()}

        lead = self._leads.get(record_id)
        if lead is None:
            entry.update({"known_lead": False, "tier": None, "response_minutes": None,
                          "target_minutes": None, "within_target": None})
        else:
            minutes = max((now - datetime.fromisoformat(lead.created_at)).total_seconds() / 60, 0.0)
            lead.responded = True
            lead.response_at = entry["responded_at"]
            # A lead that was answered no longer waits in its queue
            if lead in self.queues[lead.tier]:
                self.queues[lead.tier].remove(lead)
            entry.update({
                "known_lead": True,
                "tier": lead.tier,
                "response_minutes": round(minutes, 2),
                "target_minutes": lead.response_time_target_minutes,
                "within_target": minutes <= lead.response_time_target_minutes,
            })

        self.response_log.append(entry)
        return entry

    def get_queue_status(self) -> dict:
        """Get current queue status."""
        return {
            "queues": {tier: len(q) for tier, q in self.queues.items()},
            "total_queued": sum(len(q) for q in self.queues.values()),
            "rep_loads": self.rep_loads,
            "response_count": len(self.response_log),
        }

    def get_sla_report(self) -> dict:
        """SLA report built from the logged responses.

        ``sla_compliance_rate`` is the share of timed responses that met the
        target for their tier. It is None until a response has been logged.
        """
        queued = sum(len(q) for q in self.queues.values())
        timed = [r for r in self.response_log if r.get("response_minutes") is not None]
        within = sum(1 for r in timed if r.get("within_target"))

        by_tier = {}
        for tier in self.TIERS:
            rows = [r for r in timed if r.get("tier") == tier]
            if rows:
                met = sum(1 for r in rows if r.get("within_target"))
                by_tier[tier] = {
                    "responses": len(rows),
                    "within_target": met,
                    "compliance_rate": round(met / len(rows), 3),
                    "avg_response_minutes": round(sum(r["response_minutes"] for r in rows) / len(rows), 2),
                }

        report = {
            "response_targets": {
                "critical": "5 minutes",
                "high": "15 minutes",
                "medium": "1 hour",
                "low": "4 hours",
            },
            "total_leads_processed": max(len(self._leads), queued) + sum(
                1 for r in self.response_log if not r.get("known_lead", False)),
            "responses_logged": len(self.response_log),
            "queue_health": "healthy" if queued < 100 else "backlogged",
            "within_target": within,
            "sla_compliance_rate": round(within / len(timed), 3) if timed else None,
            "avg_response_minutes": round(sum(r["response_minutes"] for r in timed) / len(timed), 2) if timed else None,
            "by_tier": by_tier,
        }
        if not timed:
            report["note"] = "No responses logged yet, so there is no compliance rate to report."
        return report

    def _classify_tier(self, score: float | None) -> str:
        if score is None:
            return "low"
        if score >= self.thresholds["critical"]:
            return "critical"
        elif score >= self.thresholds["high"]:
            return "high"
        elif score >= self.thresholds["medium"]:
            return "medium"
        return "low"

    def _assign_rep(self, tier: str) -> str | None:
        """Assign a rep: least loaded for critical and high, round-robin for the rest."""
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
        by_name = {str(c).lower(): c for c in df.columns}
        for name in ("icp_score", "lead_score", "score"):
            if name in by_name:
                return by_name[name]
        for col in df.columns:
            if "icp_score" in str(col).lower():
                return col
        for col in df.columns:
            lower = str(col).lower()
            if "score" not in lower or "lead_priority" in lower or is_derived(col):
                continue
            if pd.api.types.is_numeric_dtype(df[col].dtype) and not pd.api.types.is_bool_dtype(df[col].dtype):
                return col
        return None
