"""Org chart / reporting structure: model hierarchical relationships within companies.

People and their managers are supplied by the caller and kept in memory. The
links between them are rebuilt after every change, so people can be added in
any order and added again without losing their reports.
"""

from __future__ import annotations

from datetime import datetime
from collections import defaultdict

from engine.columns import seniority_key, text
from engine.title_standardization import classify_title, has_keyword


class OrgChartManager:
    """Manages organizational chart / reporting structures."""

    def __init__(self):
        self.companies: dict[str, dict] = {}  # company -> {nodes, roots}
        self.people: dict[str, dict] = {}  # person_id -> info

    def add_person(self, person_id: str, name: str, title: str,
                   company: str, department: str = "",
                   reports_to: str = None) -> dict:
        """Add a person to the org chart, or update a person already in it.

        The manager named in ``reports_to`` may be added later: the link is
        made as soon as both are known. Until then the person is shown as a
        root of the company tree.
        """
        earlier = self.people.get(person_id)
        person = {
            "person_id": person_id,
            "name": name,
            "title": title,
            "company": company,
            "department": department,
            "reports_to": reports_to if reports_to != person_id else None,
            "direct_reports": [],
            "added_at": earlier["added_at"] if earlier else datetime.now().isoformat(),
        }
        self.people[person_id] = person

        # Update company structure
        if earlier and earlier.get("company") != company and earlier.get("company") in self.companies:
            self.companies[earlier["company"]]["nodes"].pop(person_id, None)
        if company not in self.companies:
            self.companies[company] = {"nodes": {}, "roots": []}
        self.companies[company]["nodes"][person_id] = person

        self._relink()
        return person

    def _relink(self) -> None:
        """Rebuild every direct-report list and every company's root list from ``reports_to``."""
        for person in self.people.values():
            person["direct_reports"] = []
        for person_id, person in self.people.items():
            manager = self.people.get(person.get("reports_to"))
            if manager is not None:
                manager["direct_reports"].append(person_id)
        for company in self.companies.values():
            # A root has no manager, or a manager who has not been added yet
            company["roots"] = [
                pid for pid, person in company["nodes"].items()
                if not person.get("reports_to") or person["reports_to"] not in self.people
            ]

    def get_direct_reports(self, person_id: str) -> list[dict]:
        """Get direct reports of a person."""
        person = self.people.get(person_id)
        if not person:
            return []
        return [self.people[r] for r in person["direct_reports"] if r in self.people]

    def get_reporting_chain(self, person_id: str) -> list[dict]:
        """Get the full reporting chain up to CEO."""
        chain = []
        current = person_id
        visited = set()
        while current and current not in visited:
            visited.add(current)
            person = self.people.get(current)
            if not person:
                break
            chain.append(person)
            current = person.get("reports_to")
        return chain

    def get_org_tree(self, company: str, root_id: str = None) -> dict:
        """Get full org tree for a company."""
        if company not in self.companies:
            return {"error": "Company not found"}

        comp = self.companies[company]
        roots = [root_id] if root_id else comp["roots"]
        visited = set()

        def build_tree(pid):
            person = self.people.get(pid)
            if not person or pid in visited:  # a reporting loop ends here
                return None
            visited.add(pid)
            reports = [build_tree(r) for r in person["direct_reports"] if r in self.people]
            return {
                "person_id": pid,
                "name": person["name"],
                "title": person["title"],
                "department": person["department"],
                "reports": [r for r in reports if r is not None],
            }

        trees = [build_tree(r) for r in roots if r in self.people]
        return {
            "company": company,
            "trees": [t for t in trees if t is not None],
            "total_people": len(comp["nodes"]),
        }

    def get_department_structure(self, company: str) -> dict:
        """Get structure by department."""
        if company not in self.companies:
            return {"error": "Company not found"}

        departments = defaultdict(list)
        for pid, person in self.companies[company]["nodes"].items():
            dept = text(person.get("department")) or "Unknown"
            departments[dept].append({
                "person_id": pid,
                "name": person["name"],
                "title": person["title"],
            })

        return {
            "company": company,
            "departments": dict(departments),
            "department_count": len(departments),
        }

    def find_decision_makers(self, company: str) -> list[dict]:
        """Find likely decision makers (people with many reports or senior titles).

        Titles are read by whole words: "Director" is not a C-level title and
        "Coordinator" is not a COO.
        """
        if company not in self.companies:
            return []

        decision_makers = []
        for pid, person in self.companies[company]["nodes"].items():
            score = 0
            title = text(person.get("title"))
            level = seniority_key(classify_title(title)["seniority"]) if title else None

            if level == "c_level":
                score += 3
            elif level == "vp":
                score += 2
            elif level == "director" or has_keyword(title, ["head of"]):
                score += 1

            # Many direct reports
            score += min(len(person["direct_reports"]), 3)

            if score >= 2:
                decision_makers.append({**person, "decision_maker_score": score})

        return sorted(decision_makers, key=lambda x: -x["decision_maker_score"])

    def get_stats(self) -> dict:
        return {
            "companies": len(self.companies),
            "total_people": len(self.people),
            "avg_people_per_company": round(
                len(self.people) / max(len(self.companies), 1), 1
            ),
        }
