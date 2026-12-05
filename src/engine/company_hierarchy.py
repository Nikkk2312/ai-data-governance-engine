"""Company hierarchy: parent and subsidiary links between companies.

Each company has at most one parent. Moving a company to a new parent takes
it off the old parent's list, and a link that would make a loop is refused.
"""

from __future__ import annotations

from collections import defaultdict


def _employee_count(company: dict) -> float:
    """Employee count as a number. Missing or unreadable counts as 0."""
    value = company.get("employees", 0)
    if isinstance(value, bool):
        return 0
    if isinstance(value, (int, float)):
        return value if value == value else 0
    try:
        return float(str(value).replace(",", "").strip())
    except (TypeError, ValueError):
        return 0


class CompanyHierarchy:
    """Manages parent-child company relationships."""

    def __init__(self):
        self.relationships: dict[str, dict] = {}  # child_id -> {parent_id, relationship_type}
        self.companies: dict[str, dict] = {}  # company_id -> metadata
        self.children_index: dict[str, list[str]] = defaultdict(list)  # parent_id -> [child_ids]

    def add_company(self, company_id: str, name: str, domain: str = "",
                    industry: str = "", employees: int = 0) -> dict:
        """Register a company in the hierarchy."""
        self.companies[company_id] = {
            "id": company_id,
            "name": name,
            "domain": domain,
            "industry": industry,
            "employees": employees,
        }
        return self.companies[company_id]

    def set_parent(self, child_id: str, parent_id: str,
                   relationship: str = "subsidiary") -> dict:
        """Set parent-child relationship between companies.

        A company that already has a parent is moved: it is taken off the
        old parent's list of children first.
        """
        if child_id == parent_id:
            return {"error": "Company cannot be its own parent"}

        # Check for circular relationships
        if self._would_create_cycle(child_id, parent_id):
            return {"error": "Would create circular relationship"}

        previous = self.relationships.get(child_id)
        if previous:
            old_children = self.children_index.get(previous["parent_id"], [])
            while child_id in old_children:
                old_children.remove(child_id)

        self.relationships[child_id] = {
            "parent_id": parent_id,
            "relationship_type": relationship,
        }
        if child_id not in self.children_index[parent_id]:
            self.children_index[parent_id].append(child_id)

        return {
            "child_id": child_id,
            "parent_id": parent_id,
            "relationship": relationship,
            "status": "linked",
        }

    def remove_parent(self, child_id: str) -> dict:
        """Remove parent relationship."""
        if child_id not in self.relationships:
            return {"error": "No parent relationship found"}

        parent_id = self.relationships[child_id]["parent_id"]
        del self.relationships[child_id]
        children = self.children_index.get(parent_id, [])
        while child_id in children:
            children.remove(child_id)

        return {"child_id": child_id, "status": "unlinked"}

    def get_parent(self, company_id: str) -> dict | None:
        """Get immediate parent of a company."""
        rel = self.relationships.get(company_id)
        if not rel:
            return None
        parent_id = rel["parent_id"]
        return {
            "parent": self.companies.get(parent_id, {"id": parent_id}),
            "relationship": rel["relationship_type"],
        }

    def _child_ids(self, company_id: str) -> list[str]:
        """Direct children, each once, and only those whose parent is still this company."""
        seen = []
        for child_id in self.children_index.get(company_id, []):
            if child_id in seen:
                continue
            if self.relationships.get(child_id, {}).get("parent_id") == company_id:
                seen.append(child_id)
        return seen

    def get_children(self, company_id: str) -> list[dict]:
        """Get all direct children of a company."""
        return [
            {
                "company": self.companies.get(cid, {"id": cid}),
                "relationship": self.relationships.get(cid, {}).get("relationship_type", "subsidiary"),
            }
            for cid in self._child_ids(company_id)
        ]

    def get_full_tree(self, company_id: str, _path: tuple = ()) -> dict:
        """Get the full hierarchy tree starting from a company."""
        company = self.companies.get(company_id, {"id": company_id})
        path = _path + (company_id,)
        children = []
        for child_id in self._child_ids(company_id):
            if child_id in path:
                continue  # never follow a loop
            children.append(self.get_full_tree(child_id, path))

        return {
            "company": company,
            "children": children,
            "child_count": len(children),
            "total_descendants": self._count_descendants(company_id),
        }

    def get_ultimate_parent(self, company_id: str) -> dict:
        """Walk up the hierarchy to find the ultimate parent."""
        current = company_id
        path = [current]

        while current in self.relationships:
            current = self.relationships[current]["parent_id"]
            if current in path:
                break  # Circular protection
            path.append(current)

        return {
            "ultimate_parent": self.companies.get(current, {"id": current}),
            "depth": len(path) - 1,
            "path": path,
        }

    def get_siblings(self, company_id: str) -> list[dict]:
        """Get companies with the same parent."""
        if company_id not in self.relationships:
            return []

        parent_id = self.relationships[company_id]["parent_id"]
        siblings = []
        for child_id in self._child_ids(parent_id):
            if child_id != company_id:
                siblings.append(self.companies.get(child_id, {"id": child_id}))

        return siblings

    def get_all_roots(self) -> list[dict]:
        """Get all companies with no parent (root/top-level)."""
        all_children = set(self.relationships.keys())
        roots = []
        for cid in self.companies:
            if cid not in all_children:
                roots.append(self.companies[cid])
        return roots

    def _descendant_ids(self, company_id: str) -> list[str]:
        """Every company below this one, each once."""
        found: list[str] = []
        seen = {company_id}
        queue = [company_id]
        while queue:
            for child_id in self._child_ids(queue.pop()):
                if child_id not in seen:
                    seen.add(child_id)
                    found.append(child_id)
                    queue.append(child_id)
        return found

    def aggregate_employees(self, company_id: str) -> dict:
        """Aggregate employee count across hierarchy. Each company is counted once."""
        company = self.companies.get(company_id, {})
        direct = _employee_count(company)
        total = direct + sum(_employee_count(self.companies.get(cid, {}))
                             for cid in self._descendant_ids(company_id))

        return {
            "company_id": company_id,
            "direct_employees": direct,
            "total_employees": total,
            "subsidiaries": len(self._child_ids(company_id)),
        }

    def get_stats(self) -> dict:
        """Get hierarchy statistics."""
        return {
            "total_companies": len(self.companies),
            "total_relationships": len(self.relationships),
            "root_companies": len(self.get_all_roots()),
            "max_depth": self._max_depth(),
        }

    def _would_create_cycle(self, child_id: str, proposed_parent: str) -> bool:
        """Check if adding this relationship would create a cycle."""
        current = proposed_parent
        visited = {child_id}
        while current in self.relationships:
            if current in visited:
                return True
            visited.add(current)
            current = self.relationships[current]["parent_id"]
        return current in visited

    def _count_descendants(self, company_id: str) -> int:
        """Count total descendants."""
        return len(self._descendant_ids(company_id))

    def _max_depth(self) -> int:
        """Calculate maximum hierarchy depth."""
        max_d = 0
        for cid in self.companies:
            depth = 0
            current = cid
            while current in self.relationships:
                depth += 1
                current = self.relationships[current]["parent_id"]
                if depth > 100:
                    break
            max_d = max(max_d, depth)
        return max_d
