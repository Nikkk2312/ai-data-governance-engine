"""Identity graph: one entity ID per person across data sources and touchpoints.

The graph lives in memory. Entity IDs stay stable for the life of the process
and are not written to disk.
"""

from __future__ import annotations

import re
import uuid
from datetime import datetime

import pandas as pd
from rapidfuzz import fuzz

from engine.columns import is_filled, text

# Mailbox providers shared by unrelated people. Two similar names at one of
# these domains are not evidence of the same person.
FREE_MAIL_DOMAINS = {
    "gmail.com", "googlemail.com", "yahoo.com", "yahoo.co.uk", "yahoo.co.in", "hotmail.com",
    "outlook.com", "live.com", "msn.com", "aol.com", "icloud.com", "me.com", "mail.com",
    "protonmail.com", "proton.me", "gmx.com", "gmx.de", "zoho.com", "yandex.com", "qq.com",
    "163.com", "rediffmail.com",
}

_NULL_WORDS = {"nan", "none", "nat", "null"}


def _clean(val) -> str | None:
    """A value as stripped text, or None when it is missing (None, NaN, blank, "nan")."""
    if not is_filled(val):
        return None
    if isinstance(val, float) and val.is_integer():
        val = int(val)  # a phone read from a spreadsheet as 4155550142.0
    s = str(val).strip()
    return s if s and s.lower() not in _NULL_WORDS else None


def _email_key(val) -> str | None:
    s = _clean(val)
    return s.lower() if s else None


def _phone_key(val) -> str | None:
    """Digits only, so "415-555-0142" and 4155550142.0 are the same phone. Under 7 digits is no phone."""
    s = _clean(val)
    if not s:
        return None
    digits = re.sub(r"\D", "", s)
    return digits if len(digits) >= 7 else None


def _linkedin_key(val) -> str | None:
    s = _clean(val)
    return s.lower().rstrip("/") if s else None


def _first(record: dict, *names):
    """The first filled value among the named record keys."""
    for name in names:
        value = _clean(record.get(name))
        if value:
            return value
    return None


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
        self.identifiers[id_type].add(str(value).strip().lower())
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
            "identifiers": {k: sorted(v) for k, v in self.identifiers.items()},
            "attributes": self.attributes,
            "sources": sorted(self.sources),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "merge_history": self.merge_history,
        }


class IdentityGraph:
    """Manages a graph of resolved entities across multiple data sources.

    Features:
    - Deterministic matching on email, phone, LinkedIn URL (case and format do not matter)
    - Fuzzy matching on first and last name inside one business email domain
    - Golden record creation (best value from all sources)
    - Merge operations
    """

    def __init__(self):
        self.nodes: dict[str, IdentityNode] = {}  # entity_id -> node
        self._email_index: dict[str, str] = {}  # email -> entity_id
        self._phone_index: dict[str, str] = {}  # phone digits -> entity_id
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

    def _lookup(self, index: dict, key: str | None) -> str | None:
        """An index hit that still points at a live entity."""
        entity_id = index.get(key) if key else None
        return entity_id if entity_id in self.nodes else None

    def _match_deterministic(self, record: dict) -> str | None:
        """Try exact match on email, phone, or LinkedIn. Keys are stored and looked up the same way."""
        for name in ("email", "email_normalized"):
            hit = self._lookup(self._email_index, _email_key(record.get(name)))
            if hit:
                return hit

        for name in ("phone", "phone_e164"):
            hit = self._lookup(self._phone_index, _phone_key(record.get(name)))
            if hit:
                return hit

        for name in ("linkedin_url", "linkedin_url_normalized"):
            hit = self._lookup(self._linkedin_index, _linkedin_key(record.get(name)))
            if hit:
                return hit

        return None

    def _match_fuzzy(self, record: dict) -> str | None:
        """Fuzzy match on first and last name within the same business email domain.

        Both names must be present on both sides, and the last names must agree
        too. Free-mail domains are skipped: "Asha Verma" and "Ashu Verma" at a
        public mailbox provider are two people.
        """
        email = _email_key(_first(record, "email", "email_normalized"))
        if not email or "@" not in email:
            return None

        domain = email.split("@")[1]
        if domain in FREE_MAIL_DOMAINS or domain not in self._domain_index:
            return None

        first_name = text(record.get("first_name")).lower()
        last_name = text(record.get("last_name")).lower()
        if not first_name or not last_name:
            return None

        full_name = f"{first_name} {last_name}"

        # Check entities in same domain
        for candidate_id in sorted(self._domain_index[domain]):
            candidate = self.nodes.get(candidate_id)
            if candidate is None:
                continue
            c_first = text(candidate.get_attribute("first_name")).lower()
            c_last = text(candidate.get_attribute("last_name")).lower()
            if not c_first or not c_last:
                continue

            if (fuzz.ratio(full_name, f"{c_first} {c_last}") >= 85
                    and fuzz.ratio(last_name, c_last) >= 80
                    and first_name[0] == c_first[0]):
                return candidate_id

        return None

    def _update_entity(self, node: IdentityNode, record: dict, source: str):
        """Update entity node with data from a record."""
        node.sources.add(source)

        # Index identifiers
        email = _email_key(_first(record, "email", "email_normalized"))
        if email:
            node.add_identifier("email", email)
            self._email_index[email] = node.entity_id

            # Domain index
            if "@" in email:
                domain = email.split("@")[1]
                self._domain_index.setdefault(domain, set()).add(node.entity_id)

        phone = _clean(_first(record, "phone", "phone_e164"))
        phone_key = _phone_key(phone)
        if phone and phone_key:
            node.add_identifier("phone", phone)
            self._phone_index[phone_key] = node.entity_id

        linkedin = _linkedin_key(_first(record, "linkedin_url", "linkedin_url_normalized"))
        if linkedin:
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
        if entity_id_1 == entity_id_2:
            return entity_id_1  # nothing to merge
        if entity_id_1 not in self.nodes or entity_id_2 not in self.nodes:
            return entity_id_1

        survivor = self.nodes[entity_id_1]
        merged = self.nodes[entity_id_2]

        # Transfer identifiers
        for id_type, values in merged.identifiers.items():
            for v in values:
                survivor.add_identifier(id_type, v)

        # Transfer attributes: fill what the survivor lacks, replace only on higher confidence
        for field, attr in merged.attributes.items():
            existing = survivor.attributes.get(field)
            if not existing or attr.get("confidence", 0.5) > existing.get("confidence", 0):
                survivor.set_attribute(field, attr["value"], attr.get("source"), attr.get("confidence", 0.5))

        # Transfer sources
        survivor.sources.update(merged.sources)

        # Record merge
        survivor.merge_history.extend(merged.merge_history)
        survivor.merge_history.append({
            "merged_entity": entity_id_2,
            "timestamp": datetime.now().isoformat(),
        })

        # Point every index entry of the merged entity at the survivor
        for index in (self._email_index, self._phone_index, self._linkedin_index):
            for key, owner in index.items():
                if owner == entity_id_2:
                    index[key] = entity_id_1
        for members in self._domain_index.values():
            if entity_id_2 in members:
                members.discard(entity_id_2)
                members.add(entity_id_1)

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
            if not is_filled(val):
                golden[field] = None
            else:
                golden[field] = str(val) if not isinstance(val, (str, int, float, bool)) else val

        # Add all identifiers
        golden["emails"] = sorted(node.identifiers.get("email", set()))
        golden["phones"] = sorted(node.identifiers.get("phone", set()))
        golden["linkedin_urls"] = sorted(node.identifiers.get("linkedin", set()))
        golden["sources"] = sorted(node.sources)
        golden["source_count"] = len(node.sources)

        return golden

    def resolve_dataframe(self, df: pd.DataFrame, source: str = "upload") -> pd.DataFrame:
        """Resolve all records in a DataFrame to entity IDs."""
        df = df.copy()
        entity_ids = [self.resolve(record, source) for record in df.to_dict("records")]
        df["entity_id"] = pd.Series(entity_ids, index=df.index, dtype=object)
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
        query_lower = text(query).lower()
        results = []
        if not query_lower:
            return results

        # Search email index
        if "@" in query_lower:
            entity_id = self._lookup(self._email_index, query_lower)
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
