"""Cross-device identity stitching: keep track of which identifiers belong to one person.

This module does no matching of its own. It records the identifiers it is
given and merges two identities only when a caller says they belong
together (``stitch``). A blank or missing identifier is never recorded, so
two unknown values can never be merged into one person. Email identifiers
are compared in lower case.
"""

from __future__ import annotations

from datetime import datetime

# Identifier types whose values are compared without regard to case.
_CASE_INSENSITIVE_TYPES = {"email", "e-mail", "mail"}


def _clean(value) -> str:
    """The value as stripped text. Missing values (None, NaN) give an empty string."""
    if value is None:
        return ""
    try:
        if value != value:  # NaN
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def _key(identifier, identifier_type) -> tuple[str, str, str]:
    """(index key, clean identifier, clean type). The key is empty when a part is missing."""
    kind = _clean(identifier_type)
    value = _clean(identifier)
    if kind.lower() in _CASE_INSENSITIVE_TYPES:
        value = value.lower()
    if not kind or not value:
        return "", value, kind
    return f"{kind}:{value}", value, kind


class CrossDeviceStitcher:
    """Links multiple device identifiers to a single person/identity."""

    def __init__(self):
        self.identities: dict[str, dict] = {}  # identity_id -> profile
        self.identifier_index: dict[str, str] = {}  # identifier -> identity_id
        self.stitch_log: list[dict] = []
        self._next_id = 1

    def record_identifier(self, identifier: str, identifier_type: str,
                          context: dict = None) -> dict:
        """Record a device/identifier sighting. Merges with existing identity if linked.

        A blank or missing identifier or type is not recorded: the result
        has action "rejected" and an "error".
        """
        key, identifier, identifier_type = _key(identifier, identifier_type)
        if not key:
            return {"action": "rejected", "identity_id": None,
                    "error": "identifier and type are both needed"}

        now = datetime.now().isoformat()

        if key in self.identifier_index:
            identity_id = self.identifier_index[key]
            identity = self.identities[identity_id]
            identity["last_seen"] = now
            identity["sightings"] += 1
            if context:
                identity["contexts"].append({
                    "identifier": key,
                    "context": context,
                    "timestamp": now,
                })
            return {"action": "updated", "identity_id": identity_id, "identity": identity}

        # New identifier: create a new identity
        identity_id = f"id_{self._next_id:06d}"
        self._next_id += 1

        self.identities[identity_id] = {
            "identity_id": identity_id,
            "identifiers": {identifier_type: [identifier]},
            "primary_identifier": key,
            "first_seen": now,
            "last_seen": now,
            "sightings": 1,
            "contexts": [],
            "stitched_from": [],
        }
        self.identifier_index[key] = identity_id

        if context:
            self.identities[identity_id]["contexts"].append({
                "identifier": key,
                "context": context,
                "timestamp": now,
            })

        return {"action": "created", "identity_id": identity_id, "identity": self.identities[identity_id]}

    def stitch(self, identifier_a: str, type_a: str,
               identifier_b: str, type_b: str,
               confidence: float = 1.0, method: str = "deterministic") -> dict:
        """Link two identifiers as belonging to the same person.

        The link is the caller's claim: ``confidence`` and ``method`` are
        stored as given and nothing is checked. When either identifier is
        blank or missing nothing is linked (action "rejected").
        """
        key_a, identifier_a, type_a = _key(identifier_a, type_a)
        key_b, identifier_b, type_b = _key(identifier_b, type_b)
        if not key_a or not key_b:
            return {"action": "rejected", "identity_id": None,
                    "error": "Both identifiers and both types are needed"}

        # Ensure both exist
        if key_a not in self.identifier_index:
            self.record_identifier(identifier_a, type_a)
        if key_b not in self.identifier_index:
            self.record_identifier(identifier_b, type_b)

        id_a = self.identifier_index[key_a]
        id_b = self.identifier_index[key_b]

        if id_a == id_b:
            return {"action": "already_linked", "identity_id": id_a}

        # Merge: keep id_a, absorb id_b
        identity_a = self.identities[id_a]
        identity_b = self.identities[id_b]

        # Merge identifiers
        for id_type, values in identity_b["identifiers"].items():
            if id_type not in identity_a["identifiers"]:
                identity_a["identifiers"][id_type] = []
            for val in values:
                if val not in identity_a["identifiers"][id_type]:
                    identity_a["identifiers"][id_type].append(val)

        # Re-index all identifiers from B to A
        for id_type, values in identity_b["identifiers"].items():
            for val in values:
                self.identifier_index[f"{id_type}:{val}"] = id_a

        # Merge metadata
        now = datetime.now().isoformat()
        identity_a["sightings"] += identity_b["sightings"]
        identity_a["contexts"].extend(identity_b["contexts"])
        identity_a["first_seen"] = min(identity_a["first_seen"], identity_b["first_seen"])
        identity_a["last_seen"] = max(identity_a["last_seen"], identity_b["last_seen"])
        identity_a["stitched_from"].extend(identity_b["stitched_from"])
        identity_a["stitched_from"].append({
            "absorbed_id": id_b,
            "confidence": confidence,
            "method": method,
            "timestamp": now,
        })

        # Remove old identity
        del self.identities[id_b]

        self.stitch_log.append({
            "surviving_id": id_a,
            "absorbed_id": id_b,
            "key_a": key_a,
            "key_b": key_b,
            "confidence": confidence,
            "method": method,
            "timestamp": now,
        })

        return {"action": "stitched", "identity_id": id_a, "identity": identity_a}

    def resolve(self, identifier: str, identifier_type: str) -> dict:
        """Resolve an identifier to its full identity profile."""
        key, identifier, identifier_type = _key(identifier, identifier_type)
        if not key or key not in self.identifier_index:
            return {"found": False, "identifier": key or f"{identifier_type}:{identifier}"}

        identity_id = self.identifier_index[key]
        return {"found": True, "identity": self.identities[identity_id]}

    def get_identity(self, identity_id: str) -> dict:
        """Get identity by ID."""
        return self.identities.get(identity_id, {"error": "Not found"})

    def get_all_identifiers(self, identity_id: str) -> list[str]:
        """Get all identifiers for an identity."""
        identity = self.identities.get(identity_id)
        if not identity:
            return []
        result = []
        for id_type, values in identity["identifiers"].items():
            for val in values:
                result.append(f"{id_type}:{val}")
        return result

    def get_stitch_log(self, limit: int = 50) -> list[dict]:
        return self.stitch_log[-limit:]

    def get_stats(self) -> dict:
        total_identifiers = sum(
            len(vals) for identity in self.identities.values()
            for vals in identity["identifiers"].values()
        )
        return {
            "total_identities": len(self.identities),
            "total_identifiers": total_identifiers,
            "total_stitches": len(self.stitch_log),
            "avg_identifiers_per_identity": round(
                total_identifiers / max(len(self.identities), 1), 2
            ),
            "identifier_types": sorted(set(
                id_type for identity in self.identities.values()
                for id_type in identity["identifiers"]
            )),
        }
