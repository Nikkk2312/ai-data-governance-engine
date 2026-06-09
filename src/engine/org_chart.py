"""Org chart / reporting structure — model hierarchical relationships within companies."""

from __future__ import annotations

from datetime import datetime
from collections import defaultdict


class OrgChartManager:
    """Manages organizational chart / reporting structures."""

    def __init__(self):
        self.companies: dict[str, dict] = {}  # company -> {nodes, edges}
        self.people: dict[str, dict] = {}  # person_id -> info

    def add_person(self, person_id: str, name: str, title: str,
                   company: str, department: str = "",
                   reports_to: str = None) -> dict:
        """Add a person to the org chart."""
        person = {
            "person_id": person_id,
            "name": name,
            "title": title,
            "company": company,
            "department": department,
            "reports_to": reports_to,
            "direct_reports": [],
            "added_at": datetime.now().isoformat(),
        }
        self.people[person_id] = person

        # Update company structure
        if company not in self.companies:
            self.companies[company] = {"nodes": {}, "roots": []}

        self.companies[company]["nodes"][person_id] = person

        # Link to manager
        if reports_to and reports_to in self.people:
            if person_id not in self.people[reports_to]["direct_reports"]:
                self.people[reports_to]["direct_reports"].append(person_id)
        elif not reports_to:
            self.companies[company]["roots"].append(person_id)

        return person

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

        def build_tree(pid):
            person = self.people.get(pid)
            if not person:
                return None
            return {
                "person_id": pid,
                "name": person["name"],
                "title": person["title"],
                "department": person["department"],
                "reports": [build_tree(r) for r in person["direct_reports"] if r in self.people],
            }

        return {
            "company": company,
            "trees": [build_tree(r) for r in roots if r in self.people],
            "total_people": len(comp["nodes"]),
        }

    def get_department_structure(self, company: str) -> dict:
        """Get structure by department."""
        if company not in self.companies:
            return {"error": "Company not found"}

        departments = defaultdict(list)
        for pid, person in self.companies[company]["nodes"].items():
            dept = person.get("department", "Unknown")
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
        """Find likely decision makers (people with many reports or senior titles)."""
        if company not in self.companies:
            return []

        decision_makers = []
        for pid, person in self.companies[company]["nodes"].items():
            score = 0
            title_lower = person["title"].lower()

            # C-level
            if any(x in title_lower for x in ["chief", "ceo", "cto", "cfo", "cmo", "coo"]):
                score += 3
            elif any(x in title_lower for x in ["vp", "vice president", "svp", "evp"]):
                score += 2
            elif any(x in title_lower for x in ["director", "head of"]):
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
