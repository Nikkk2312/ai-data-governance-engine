"""Weighted lead distribution: proportional routing based on rep weight and daily capacity."""

from __future__ import annotations

from datetime import date, datetime
from collections import defaultdict
import random


def _weight(value) -> float:
    """A weight as a number. Missing, negative or unreadable weights count as 0 (no leads)."""
    if isinstance(value, bool):
        return 0.0
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return number if number > 0 else 0.0  # NaN fails the comparison and becomes 0


class WeightedDistributor:
    """Distributes leads to reps based on configurable weights."""

    def __init__(self):
        self.reps: dict[str, dict] = {}
        self.assignments: list[dict] = []
        self.stats_by_rep: dict[str, dict] = defaultdict(
            lambda: {"assigned": 0, "accepted": 0, "rejected": 0}
        )
        # The day the "today_assigned" counters belong to
        self._counts_date: date = date.today()

    def add_rep(self, rep_id: str, name: str, weight: float = 1.0,
                max_daily: int = 50, skills: list[str] = None,
                territories: list[str] = None) -> dict:
        """Add a sales rep with distribution weight. A weight of 0 means the rep gets no leads."""
        self.reps[rep_id] = {
            "id": rep_id,
            "name": name,
            "weight": weight,
            "max_daily": max_daily,
            "skills": skills or [],
            "territories": territories or [],
            "active": True,
            "today_assigned": 0,
            "total_assigned": 0,
        }
        return self.reps[rep_id]

    def update_weight(self, rep_id: str, weight: float) -> dict:
        if rep_id not in self.reps:
            return {"error": "Rep not found"}
        self.reps[rep_id]["weight"] = weight
        return {"rep_id": rep_id, "new_weight": weight}

    def set_active(self, rep_id: str, active: bool) -> dict:
        if rep_id not in self.reps:
            return {"error": "Rep not found"}
        self.reps[rep_id]["active"] = active
        return {"rep_id": rep_id, "active": active}

    def assign_lead(self, lead_data: dict = None, territory: str = None,
                    skill_required: str = None) -> dict:
        """Assign a lead using weighted distribution."""
        eligible = self._get_eligible_reps(territory, skill_required)

        if not eligible:
            return {"error": "No eligible reps available"}

        # Weighted random selection
        selected = self._weighted_select(eligible)

        assignment = {
            "rep_id": selected["id"],
            "rep_name": selected["name"],
            "lead_data": lead_data or {},
            "territory": territory,
            "skill_required": skill_required,
            "timestamp": datetime.now().isoformat(),
            "method": "weighted_random",
        }
        self.assignments.append(assignment)

        # Update counters
        self.reps[selected["id"]]["today_assigned"] += 1
        self.reps[selected["id"]]["total_assigned"] += 1
        self.stats_by_rep[selected["id"]]["assigned"] += 1

        return assignment

    def assign_batch(self, leads: list[dict], territory: str = None) -> list[dict]:
        """Assign a batch of leads using weighted distribution."""
        results = []
        for lead in leads:
            result = self.assign_lead(lead, territory)
            results.append(result)
        return results

    def record_response(self, rep_id: str, accepted: bool) -> dict:
        """Record that a rep accepted or rejected an assigned lead. Feeds the acceptance rate."""
        if rep_id not in self.reps:
            return {"error": "Rep not found"}
        stats = self.stats_by_rep[rep_id]
        stats["accepted" if accepted else "rejected"] += 1
        return {"rep_id": rep_id, "accepted": bool(accepted), "stats": dict(stats)}

    def get_distribution_preview(self, count: int = 100) -> dict:
        """Preview how N leads would be distributed by weight.

        Reps with weight 0 are listed with 0 expected leads. The preview does
        not cap a rep at the capacity left for today (``capacity_remaining``).
        """
        self._roll_day()
        listed = [
            rep for rep in self.reps.values()
            if rep["active"] and rep["today_assigned"] < rep["max_daily"]
        ]
        total_weight = sum(_weight(r["weight"]) for r in listed)
        if not listed or total_weight <= 0:
            return {"error": "No eligible reps"}

        preview = {}
        for rep in listed:
            share = _weight(rep["weight"]) / total_weight
            preview[rep["name"]] = {
                "expected_leads": round(count * share),
                "weight": rep["weight"],
                "weight_pct": round(share * 100, 1),
                "capacity_remaining": rep["max_daily"] - rep["today_assigned"],
            }
        return preview

    def reset_daily_counts(self) -> dict:
        """Reset daily assignment counters.

        This also happens by itself the first time a lead is assigned on a new day.
        """
        for rep in self.reps.values():
            rep["today_assigned"] = 0
        self._counts_date = date.today()
        return {"reset": True, "reps": len(self.reps)}

    def _roll_day(self) -> None:
        """Start the daily counters again when the date has changed since they were last used."""
        if self._counts_date != date.today():
            self.reset_daily_counts()

    def get_rep_stats(self, rep_id: str) -> dict:
        """Counters for one rep. ``acceptance_rate`` is None until a response is recorded."""
        if rep_id not in self.reps:
            return {"error": "Rep not found"}
        rep = self.reps[rep_id]
        stats = self.stats_by_rep[rep_id]
        responses = stats["accepted"] + stats["rejected"]
        return {
            **rep,
            "stats": dict(stats),
            "responses_recorded": responses,
            "acceptance_rate": round(stats["accepted"] / responses, 2) if responses else None,
        }

    def list_reps(self) -> list[dict]:
        return list(self.reps.values())

    def get_stats(self) -> dict:
        self._roll_day()
        return {
            "total_reps": len(self.reps),
            "active_reps": sum(1 for r in self.reps.values() if r["active"]),
            "total_assignments": len(self.assignments),
            "today_assignments": sum(r["today_assigned"] for r in self.reps.values()),
        }

    def _get_eligible_reps(self, territory: str = None, skill: str = None) -> list[dict]:
        """Get reps eligible for assignment: active, weight above 0, under today's limit."""
        self._roll_day()
        eligible = []
        for rep in self.reps.values():
            if not rep["active"]:
                continue
            if _weight(rep["weight"]) <= 0:
                continue
            if rep["today_assigned"] >= rep["max_daily"]:
                continue
            if territory and rep["territories"] and territory not in rep["territories"]:
                continue
            if skill and rep["skills"] and skill not in rep["skills"]:
                continue
            eligible.append(rep)
        return eligible

    def _weighted_select(self, reps: list[dict]) -> dict:
        """Select a rep using weighted random."""
        total_weight = sum(_weight(r["weight"]) for r in reps)
        r = random.uniform(0, total_weight)
        cumulative = 0
        for rep in reps:
            cumulative += _weight(rep["weight"])
            if r <= cumulative:
                return rep
        return reps[-1]  # fallback
