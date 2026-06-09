"""Identity graph — persistent entity IDs across all data sources and touchpoints."""

from __future__ import annotations

import hashlib
import uuid
from datetime import datetime

import pandas as pd
from rapidfuzz import fuzz


class IdentityNode:
    """A single entity in the identity graph."""

    def __init__(self, entity_id: str = None):
        self.entity_id = entity_id or f"ent_{uuid.uuid4().hex[:12]}"
        self.identifiers: dict[str, set] = {}  # type -> set of values
        self.attributes: dict[str, dict] = {}  # field -> {value, source, confidence, updated_at}
        self.sources: set[str] = set()
        self.created_at = datetime.now().isoformat()
        self.updated_at = datetime.now().isoformat()
        self.merge_history: list[dict] = []

    def add_identifier(self, id_type: str, value: str):
        """Add an identifier (email, phone, linkedin_url, etc.)."""
        if id_type not in self.identifiers:
            self.identifiers[id_type] = set()
        self.identifiers[id_type].add(value.strip().lower())
        self.updated_at = datetime.now().isoformat()

    def set_attribute(self, field: str, value, source: str = None, confidence: float = 1.0):
        """Set an attribute with provenance."""
        existing = self.attributes.get(field)
        # Only overwrite if new confidence is higher or existing is empty
        if not existing or confidence >= existing.get("confidence", 0):
            self.attributes[field] = {
                "value": value,
                "source": source,
                "confidence": confidence,
                "updated_at": datetime.now().isoformat(),
            }
        self.updated_at = datetime.now().isoformat()

    def get_attribute(self, field: str):
        """Get the best attribute value."""
        attr = self.attributes.get(field)
        return attr["value"] if attr else None

    def to_dict(self) -> dict:
        return {
            "entity_id": self.entity_id,
            "identifiers": {k: list(v) for k, v in self.identifiers.items()},
            "attributes": self.attributes,
            "sources": list(self.sources),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "merge_history": self.merge_history,
        }


class IdentityGraph:
    """Manages a graph of resolved entities across multiple data sources.

    Features:
    - Deterministic matching on email, phone, LinkedIn URL
    - Fuzzy matching on name + company
    - Golden record creation (best value from all sources)
    - Merge/split operations
    """

    def __init__(self):
        self.nodes: dict[str, IdentityNode] = {}  # entity_id -> node
        self._email_index: dict[str, str] = {}  # email -> entity_id
        self._phone_index: dict[str, str] = {}  # phone -> entity_id
        self._linkedin_index: dict[str, str] = {}  # linkedin_url -> entity_id
        self._domain_index: dict[str, set] = {}  # domain -> set of entity_ids

    def resolve(self, record: dict, source: str = "unknown") -> str:
        """Resolve a record to an entity. Creates new entity if no match found.

        Returns entity_id.
        """
        # Try deterministic matches first
        entity_id = self._match_deterministic(record)

        if entity_id:
            node = self.nodes[entity_id]
        else:
            # Try fuzzy match
            entity_id = self._match_fuzzy(record)
            if entity_id:
                node = self.nodes[entity_id]
            else:
                # Create new entity
                node = IdentityNode()
                entity_id = node.entity_id
                self.nodes[entity_id] = node

        # Update the entity with record data
        self._update_entity(node, record, source)
        return entity_id

    def _match_deterministic(self, record: dict) -> str | None:
        """Try exact match on email, phone, or LinkedIn."""
        # Email match
        email = record.get("email") or record.get("email_normalized")
        if email:
            email = str(email).strip().lower()
            if email in self._email_index:
                return self._email_index[email]

        # Phone match
        phone = record.get("phone") or record.get("phone_e164")
        if phone:
            phone = str(phone).strip()
            if phone in self._phone_index:
                return self._phone_index[phone]

        # LinkedIn match
        linkedin = record.get("linkedin_url") or record.get("linkedin_url_normalized")
        if linkedin:
            linkedin = str(linkedin).strip().lower()
            if linkedin in self._linkedin_index:
                return self._linkedin_index[linkedin]

        return None

    def _match_fuzzy(self, record: dict) -> str | None:
        """Try fuzzy match on name + company within same domain."""
        email = record.get("email") or record.get("email_normalized")
        if not email or "@" not in str(email):
            return None

        domain = str(email).split("@")[1].lower()
        if domain not in self._domain_index:
            return None

        first_name = str(record.get("first_name", "")).lower().strip()
        last_name = str(record.get("last_name", "")).lower().strip()
        if not first_name and not last_name:
            return None

        full_name = f"{first_name} {last_name}".strip()

        # Check entities in same domain
        for candidate_id in self._domain_index[domain]:
            candidate = self.nodes[candidate_id]
            c_first = str(candidate.get_attribute("first_name") or "").lower()
            c_last = str(candidate.get_attribute("last_name") or "").lower()
            c_full = f"{c_first} {c_last}".strip()

            if c_full and full_name:
                similarity = fuzz.ratio(full_name, c_full)
                if similarity >= 85:
                    return candidate_id

        return None

    def _update_entity(self, node: IdentityNode, record: dict, source: str):
        """Update entity node with data from a record."""
        node.sources.add(source)

        def _clean(val):
            """Ensure value is JSON-safe (handle pandas NaN)."""
            if val is None:
                return None
            if isinstance(val, float) and val != val:  # NaN check
                return None
            s = str(val).strip()
            return s if s and s.lower() not in ("nan", "none", "nat") else None

        # Index identifiers
        email = _clean(record.get("email") or record.get("email_normalized"))
        if email:
            node.add_identifier("email", email)
            self._email_index[email] = node.entity_id

            # Domain index
            if "@" in email:
                domain = email.split("@")[1]
                if domain not in self._domain_index:
                    self._domain_index[domain] = set()
                self._domain_index[domain].add(node.entity_id)

        phone = _clean(record.get("phone") or record.get("phone_e164"))
        if phone:
            node.add_identifier("phone", phone)
            self._phone_index[phone] = node.entity_id

        linkedin = _clean(record.get("linkedin_url") or record.get("linkedin_url_normalized"))
        if linkedin:
            linkedin = linkedin.lower()
            node.add_identifier("linkedin", linkedin)
            self._linkedin_index[linkedin] = node.entity_id

        # Set attributes
        field_mapping = {
            "first_name": 0.9,
            "last_name": 0.9,
            "company": 0.8,
            "title": 0.8,
            "industry": 0.7,
            "country": 0.7,
            "city": 0.7,
            "state": 0.7,
        }

        for field, confidence in field_mapping.items():
            value = _clean(record.get(field))
            if value:
                node.set_attribute(field, value, source=source, confidence=confidence)

    def merge_entities(self, entity_id_1: str, entity_id_2: str) -> str:
        """Merge two entities into one. Returns the surviving entity_id."""
        if entity_id_1 not in self.nodes or entity_id_2 not in self.nodes:
            return entity_id_1

        survivor = self.nodes[entity_id_1]
        merged = self.nodes[entity_id_2]

        # Transfer identifiers
        for id_type, values in merged.identifiers.items():
            for v in values:
                survivor.add_identifier(id_type, v)

        # Transfer attributes (only if higher confidence)
        for field, attr in merged.attributes.items():
            survivor.set_attribute(field, attr["value"], attr.get("source"), attr.get("confidence", 0.5))

        # Transfer sources
        survivor.sources.update(merged.sources)

        # Record merge
        survivor.merge_history.append({
            "merged_entity": entity_id_2,
            "timestamp": datetime.now().isoformat(),
        })

        # Update indexes
        for email in merged.identifiers.get("email", set()):
            self._email_index[email] = entity_id_1
        for phone in merged.identifiers.get("phone", set()):
            self._phone_index[phone] = entity_id_1
        for li in merged.identifiers.get("linkedin", set()):
            self._linkedin_index[li] = entity_id_1

        # Remove merged node
        del self.nodes[entity_id_2]
        return entity_id_1

    def get_golden_record(self, entity_id: str) -> dict | None:
        """Get the golden record (best canonical representation) for an entity."""
        node = self.nodes.get(entity_id)
        if not node:
            return None

        golden = {"entity_id": entity_id}
        for field, attr in node.attributes.items():
            val = attr["value"]
            # Handle pandas NaN/None
            if val is None or (isinstance(val, float) and val != val):
                golden[field] = None
            else:
                golden[field] = str(val) if not isinstance(val, (str, int, float, bool)) else val

        # Add all identifiers
        golden["emails"] = list(node.identifiers.get("email", set()))
        golden["phones"] = list(node.identifiers.get("phone", set()))
        golden["linkedin_urls"] = list(node.identifiers.get("linkedin", set()))
        golden["sources"] = list(node.sources)
        golden["source_count"] = len(node.sources)

        return golden

    def resolve_dataframe(self, df: pd.DataFrame, source: str = "upload") -> pd.DataFrame:
        """Resolve all records in a DataFrame to entity IDs."""
        df = df.copy()
        entity_ids = []
        for _, row in df.iterrows():
            record = row.to_dict()
            entity_id = self.resolve(record, source)
            entity_ids.append(entity_id)
        df["entity_id"] = entity_ids
        return df

    def get_stats(self) -> dict:
        """Get identity graph statistics."""
        total_emails = len(self._email_index)
        total_phones = len(self._phone_index)
        multi_source = sum(1 for n in self.nodes.values() if len(n.sources) > 1)

        return {
            "total_entities": len(self.nodes),
            "total_emails_indexed": total_emails,
            "total_phones_indexed": total_phones,
            "total_linkedin_indexed": len(self._linkedin_index),
            "multi_source_entities": multi_source,
            "merge_count": sum(len(n.merge_history) for n in self.nodes.values()),
        }

    def search(self, query: str) -> list[dict]:
        """Search entities by email, name, or company."""
        query_lower = query.strip().lower()
        results = []

        # Search email index
        if "@" in query_lower:
            entity_id = self._email_index.get(query_lower)
            if entity_id:
                results.append(self.get_golden_record(entity_id))
            return results

        # Search by name/company
        for node in self.nodes.values():
            name = f"{node.get_attribute('first_name') or ''} {node.get_attribute('last_name') or ''}".strip().lower()
            company = str(node.get_attribute("company") or "").lower()
            if query_lower in name or query_lower in company:
                results.append(self.get_golden_record(node.entity_id))
                if len(results) >= 10:
                    break

        return results
