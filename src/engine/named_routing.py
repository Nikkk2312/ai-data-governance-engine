"""Named account routing: route leads from specific accounts to specific reps.

A lead matches an account by company name, or by its email or website domain.
The fallback strategy is stored and returned for the caller to act on. This
module does not run the fallback itself.
"""

from __future__ import annotations

import re
from datetime import datetime

from engine.columns import text

# Words dropped from an account name before it is compared with a domain
_LEGAL_WORDS = {
    "inc", "incorporated", "llc", "ltd", "limited", "corp", "corporation", "co", "company", "gmbh", "plc",
    "sa", "ag", "bv", "pvt", "pty", "the",
}


def _domain_of(value) -> str:
    """A bare domain in lower case: no scheme, no "www.", no path, no mailbox."""
    domain = text(value).lower()
    if "@" in domain:
        domain = domain.rsplit("@", 1)[-1]
    domain = re.sub(r"^[a-z]+://", "", domain)
    domain = domain.split("/", 1)[0].split(":", 1)[0]
    if domain.startswith("www."):
        domain = domain[4:]
    return domain.strip(".")


def _name_key(account_name) -> str:
    """An account name as one lower-case word without legal suffixes: "Harbor Sample Co" gives "harborsample"."""
    words = [w for w in re.split(r"[^a-z0-9]+", text(account_name).lower()) if w]
    kept = [w for w in words if w not in _LEGAL_WORDS] or words
    return "".join(kept)


class NamedAccountRouter:
    """Routes leads from named/target accounts to their assigned owners."""

    def __init__(self):
        self.account_assignments: dict[str, dict] = {}  # account_key -> {rep_id, ...}
        self.routing_history: list[dict] = []
        self.fallback_strategy = "round_robin"
        self.reps: dict[str, dict] = {}
        self.unmatched_count = 0

    def assign_account(self, account_name: str, rep_id: str, rep_name: str = "",
                       priority: str = "standard", notes: str = "", domain: str = "") -> dict:
        """Assign a named account to a specific rep.

        ``domain`` is the account's email or website domain. Leads from that
        domain are routed to the rep even when their company name is spelled
        differently.
        """
        key = text(account_name).lower()
        if not key:
            return {"error": "account_name is required"}
        self.account_assignments[key] = {
            "account_name": text(account_name),
            "rep_id": rep_id,
            "rep_name": rep_name or rep_id,
            "priority": priority,
            "notes": notes,
            "domain": _domain_of(domain),
            "assigned_at": datetime.now().isoformat(),
        }
        return self.account_assignments[key]

    def bulk_assign(self, assignments: list[dict]) -> dict:
        """Bulk assign accounts to reps. Rows without an account name or a rep are skipped."""
        assigned = 0
        skipped = 0
        for a in assignments or []:
            if not isinstance(a, dict) or not text(a.get("account_name")) or not text(a.get("rep_id")):
                skipped += 1
                continue
            self.assign_account(
                account_name=a["account_name"],
                rep_id=a["rep_id"],
                rep_name=a.get("rep_name", ""),
                priority=a.get("priority", "standard"),
                notes=a.get("notes", ""),
                domain=a.get("domain", ""),
            )
            assigned += 1
        return {"assigned": assigned, "skipped": skipped, "total_accounts": len(self.account_assignments)}

    def unassign_account(self, account_name: str) -> dict:
        key = text(account_name).lower()
        if key in self.account_assignments:
            del self.account_assignments[key]
            return {"unassigned": True, "account": account_name}
        return {"error": "Account not found"}

    def _match_domain(self, domain: str) -> dict | None:
        """The account a domain belongs to.

        First by the domain stored with the account (the lead's domain may be a
        subdomain of it). Then by name: the first label of the domain has to
        equal the account name without spaces and legal suffixes.
        """
        if not domain:
            return None
        for assignment in self.account_assignments.values():
            stored = assignment.get("domain")
            if stored and (domain == stored or domain.endswith("." + stored)):
                return assignment
        label = domain.split(".", 1)[0]
        for assignment in self.account_assignments.values():
            if label and label == _name_key(assignment["account_name"]):
                return assignment
        return None

    def route_lead(self, lead_data: dict) -> dict:
        """Route a lead based on named account matching."""
        lead_data = lead_data if isinstance(lead_data, dict) else {}
        company = text(lead_data.get("company") or lead_data.get("account")).lower()
        domain = _domain_of(
            lead_data.get("domain") or lead_data.get("email_domain") or lead_data.get("website")
            or lead_data.get("email")
        )

        # Try exact company match
        assignment = self.account_assignments.get(company) if company else None
        method = "named_account"

        # Try domain match
        if assignment is None:
            assignment = self._match_domain(domain)
            method = "domain_match"

        if assignment is not None:
            result = {
                "routed": True,
                "method": method,
                "rep_id": assignment["rep_id"],
                "rep_name": assignment["rep_name"],
                "account": assignment["account_name"],
                "priority": assignment["priority"],
            }
            self.routing_history.append({**result, "timestamp": datetime.now().isoformat(), "lead": lead_data})
            return result

        # Fallback: the strategy is returned for the caller to apply
        self.unmatched_count += 1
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
        return [a for a in known_accounts or [] if text(a) and text(a).lower() not in assigned_keys]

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
            "unmatched_leads": self.unmatched_count,
            "accounts_by_rep": rep_counts,
            "fallback_strategy": self.fallback_strategy,
        }
