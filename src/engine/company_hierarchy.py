"""Company hierarchy — parent/subsidiary relationship mapping."""

from __future__ import annotations

from collections import defaultdict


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
        """Set parent-child relationship between companies."""
        if child_id == parent_id:
            return {"error": "Company cannot be its own parent"}

        # Check for circular relationships
        if self._would_create_cycle(child_id, parent_id):
            return {"error": "Would create circular relationship"}

        self.relationships[child_id] = {
            "parent_id": parent_id,
            "relationship_type": relationship,
        }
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
        if child_id in self.children_index[parent_id]:
            self.children_index[parent_id].remove(child_id)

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

    def get_children(self, company_id: str) -> list[dict]:
        """Get all direct children of a company."""
        child_ids = self.children_index.get(company_id, [])
        return [
            {
                "company": self.companies.get(cid, {"id": cid}),
                "relationship": self.relationships.get(cid, {}).get("relationship_type", "subsidiary"),
            }
            for cid in child_ids
        ]

    def get_full_tree(self, company_id: str) -> dict:
        """Get the full hierarchy tree starting from a company."""
        company = self.companies.get(company_id, {"id": company_id})
        children = []
        for child_id in self.children_index.get(company_id, []):
            children.append(self.get_full_tree(child_id))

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
        for child_id in self.children_index.get(parent_id, []):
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

    def aggregate_employees(self, company_id: str) -> dict:
        """Aggregate employee count across hierarchy."""
        company = self.companies.get(company_id, {})
        total = company.get("employees", 0)

        for child_id in self.children_index.get(company_id, []):
            child_agg = self.aggregate_employees(child_id)
            total += child_agg["total_employees"]

        return {
            "company_id": company_id,
            "direct_employees": company.get("employees", 0),
            "total_employees": total,
            "subsidiaries": len(self.children_index.get(company_id, [])),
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
        """Count total descendants recursively."""
        count = 0
        for child_id in self.children_index.get(company_id, []):
            count += 1 + self._count_descendants(child_id)
        return count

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
