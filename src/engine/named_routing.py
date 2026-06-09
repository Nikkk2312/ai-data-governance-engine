"""Named account routing — route specific accounts to specific reps."""

from __future__ import annotations

from datetime import datetime


class NamedAccountRouter:
    """Routes leads from named/target accounts to their assigned owners."""

    def __init__(self):
        self.account_assignments: dict[str, dict] = {}  # account_key -> {rep_id, ...}
        self.routing_history: list[dict] = []
        self.fallback_strategy = "round_robin"
        self.reps: dict[str, dict] = {}

    def assign_account(self, account_name: str, rep_id: str, rep_name: str = "",
                       priority: str = "standard", notes: str = "") -> dict:
        """Assign a named account to a specific rep."""
        key = account_name.lower().strip()
        self.account_assignments[key] = {
            "account_name": account_name,
            "rep_id": rep_id,
            "rep_name": rep_name or rep_id,
            "priority": priority,
            "notes": notes,
            "assigned_at": datetime.now().isoformat(),
        }
        return self.account_assignments[key]

    def bulk_assign(self, assignments: list[dict]) -> dict:
        """Bulk assign accounts to reps."""
        assigned = 0
        for a in assignments:
            self.assign_account(
                account_name=a["account_name"],
                rep_id=a["rep_id"],
                rep_name=a.get("rep_name", ""),
                priority=a.get("priority", "standard"),
            )
            assigned += 1
        return {"assigned": assigned, "total_accounts": len(self.account_assignments)}

    def unassign_account(self, account_name: str) -> dict:
        key = account_name.lower().strip()
        if key in self.account_assignments:
            del self.account_assignments[key]
            return {"unassigned": True, "account": account_name}
        return {"error": "Account not found"}

    def route_lead(self, lead_data: dict) -> dict:
        """Route a lead based on named account matching."""
        company = lead_data.get("company", lead_data.get("account", "")).lower().strip()
        domain = lead_data.get("domain", lead_data.get("email_domain", "")).lower().strip()

        # Try exact company match
        if company in self.account_assignments:
            assignment = self.account_assignments[company]
            result = {
                "routed": True,
                "method": "named_account",
                "rep_id": assignment["rep_id"],
                "rep_name": assignment["rep_name"],
                "account": assignment["account_name"],
                "priority": assignment["priority"],
            }
            self.routing_history.append({**result, "timestamp": datetime.now().isoformat(), "lead": lead_data})
            return result

        # Try domain match
        for key, assignment in self.account_assignments.items():
            if domain and domain in key:
                result = {
                    "routed": True,
                    "method": "domain_match",
                    "rep_id": assignment["rep_id"],
                    "rep_name": assignment["rep_name"],
                    "account": assignment["account_name"],
                    "priority": assignment["priority"],
                }
                self.routing_history.append({**result, "timestamp": datetime.now().isoformat(), "lead": lead_data})
                return result

        # Fallback
        return {
            "routed": False,
            "method": "no_match",
            "fallback_strategy": self.fallback_strategy,
            "message": "No named account match found",
        }

    def get_rep_accounts(self, rep_id: str) -> list[dict]:
        """Get all accounts assigned to a rep."""
        return [
            a for a in self.account_assignments.values()
            if a["rep_id"] == rep_id
        ]

    def get_all_assignments(self) -> list[dict]:
        return list(self.account_assignments.values())

    def get_unassigned_accounts(self, known_accounts: list[str]) -> list[str]:
        """Find accounts from a list that don't have routing rules."""
        assigned_keys = set(self.account_assignments.keys())
        return [a for a in known_accounts if a.lower().strip() not in assigned_keys]

    def set_fallback(self, strategy: str) -> dict:
        """Set fallback routing strategy for unmatched accounts."""
        valid = ["round_robin", "territory", "queue", "random"]
        if strategy not in valid:
            return {"error": f"Invalid strategy. Options: {valid}"}
        self.fallback_strategy = strategy
        return {"fallback_strategy": strategy}

    def get_routing_history(self, limit: int = 50) -> list[dict]:
        return self.routing_history[-limit:]

    def get_stats(self) -> dict:
        rep_counts = {}
        for a in self.account_assignments.values():
            rep = a["rep_name"]
            rep_counts[rep] = rep_counts.get(rep, 0) + 1

        return {
            "total_named_accounts": len(self.account_assignments),
            "total_routes_processed": len(self.routing_history),
            "accounts_by_rep": rep_counts,
            "fallback_strategy": self.fallback_strategy,
        }
