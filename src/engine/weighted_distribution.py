"""Weighted lead distribution — proportional routing based on rep capacity."""

from __future__ import annotations

from datetime import datetime
from collections import defaultdict
import random


class WeightedDistributor:
    """Distributes leads to reps based on configurable weights."""

    def __init__(self):
        self.reps: dict[str, dict] = {}
        self.assignments: list[dict] = []
        self.stats_by_rep: dict[str, dict] = defaultdict(
            lambda: {"assigned": 0, "accepted": 0, "rejected": 0}
        )

    def add_rep(self, rep_id: str, name: str, weight: float = 1.0,
                max_daily: int = 50, skills: list[str] = None,
                territories: list[str] = None) -> dict:
        """Add a sales rep with distribution weight."""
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

    def get_distribution_preview(self, count: int = 100) -> dict:
        """Preview how N leads would be distributed."""
        eligible = self._get_eligible_reps()
        if not eligible:
            return {"error": "No eligible reps"}

        total_weight = sum(r["weight"] for r in eligible)
        preview = {}
        for rep in eligible:
            expected = round(count * (rep["weight"] / total_weight))
            preview[rep["name"]] = {
                "expected_leads": expected,
                "weight": rep["weight"],
                "weight_pct": round(rep["weight"] / total_weight * 100, 1),
                "capacity_remaining": rep["max_daily"] - rep["today_assigned"],
            }
        return preview

    def reset_daily_counts(self) -> dict:
        """Reset daily assignment counters (call at start of day)."""
        for rep in self.reps.values():
            rep["today_assigned"] = 0
        return {"reset": True, "reps": len(self.reps)}

    def get_rep_stats(self, rep_id: str) -> dict:
        if rep_id not in self.reps:
            return {"error": "Rep not found"}
        rep = self.reps[rep_id]
        stats = self.stats_by_rep[rep_id]
        return {
            **rep,
            "stats": dict(stats),
            "acceptance_rate": round(
                stats["accepted"] / max(stats["assigned"], 1), 2
            ),
        }

    def list_reps(self) -> list[dict]:
        return list(self.reps.values())

    def get_stats(self) -> dict:
        return {
            "total_reps": len(self.reps),
            "active_reps": sum(1 for r in self.reps.values() if r["active"]),
            "total_assignments": len(self.assignments),
            "today_assignments": sum(r["today_assigned"] for r in self.reps.values()),
        }

    def _get_eligible_reps(self, territory: str = None, skill: str = None) -> list[dict]:
        """Get reps eligible for assignment."""
        eligible = []
        for rep in self.reps.values():
            if not rep["active"]:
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
        total_weight = sum(r["weight"] for r in reps)
        r = random.uniform(0, total_weight)
        cumulative = 0
        for rep in reps:
            cumulative += rep["weight"]
            if r <= cumulative:
                return rep
        return reps[-1]  # fallback
