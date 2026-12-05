"""Right to deletion: track erasure requests and run them against registered systems.

This module keeps the request log and calls a delete handler for each system
that has one registered with ``register_handler``. A system with no handler is
reported as "not_connected": nothing is deleted there and nothing is claimed.
Out of the box no handler is registered, so every result is marked simulated.
"""

from __future__ import annotations

import uuid
from datetime import datetime

NOT_CONNECTED_NOTE = "No connector is registered for this system, so nothing was deleted or checked there."
SIMULATED_NOTE = (
    "Some systems have no connector registered. For those systems this is a record of the request only: "
    "no data was deleted and no deletion was verified."
)


class RightToDeletionManager:
    """Manages right-to-deletion requests across connected systems."""

    def __init__(self):
        self.deletion_requests: dict[str, dict] = {}
        self.deletion_log: list[dict] = []
        # Names of the systems a request has to reach. A system only counts as
        # connected once a handler is registered for it.
        self.connected_systems: list[str] = [
            "primary_database", "enrichment_cache", "identity_graph",
            "audit_log", "analytics", "email_system", "crm",
        ]
        self.handlers: dict[str, dict] = {}

    def register_handler(self, system_name: str, delete, verify=None) -> dict:
        """Connect a system.

        ``delete(subject_id, email)`` removes the subject's data and returns the
        number of records removed. ``verify(subject_id, email)`` is optional and
        returns True while data for the subject is still found.
        """
        if system_name not in self.connected_systems:
            self.connected_systems.append(system_name)
        self.handlers[system_name] = {"delete": delete, "verify": verify}
        return {"system": system_name, "status": "connected", "can_verify": verify is not None}

    def submit_request(self, subject_id: str, email: str = "",
                       reason: str = "gdpr_article_17",
                       requested_by: str = "data_subject") -> dict:
        """Submit a right-to-deletion request."""
        request_id = f"del_{uuid.uuid4().hex[:12]}"

        self.deletion_requests[request_id] = {
            "request_id": request_id,
            "subject_id": subject_id,
            "email": email,
            "reason": reason,
            "requested_by": requested_by,
            "status": "pending",
            "submitted_at": datetime.now().isoformat(),
            "systems_processed": [],
            "systems_pending": list(self.connected_systems),
            "completed_at": None,
        }
        return self.deletion_requests[request_id]

    def process_request(self, request_id: str) -> dict:
        """Run a deletion request against every system that is still pending.

        A system is only moved to ``systems_processed`` when its handler ran
        without an error. The request is "completed" when no system is left,
        "partial" when some were processed, and "not_connected" when none
        could be reached.
        """
        if request_id not in self.deletion_requests:
            return {"error": "Request not found"}

        request = self.deletion_requests[request_id]
        if request["status"] == "completed":
            return {"error": "Already completed"}

        results = []
        for system in request["systems_pending"][:]:
            result = self._delete_from_system(system, request["subject_id"], request["email"])
            results.append(result)
            if result["deleted"]:
                request["systems_processed"].append(system)
                request["systems_pending"].remove(system)

        if not request["systems_pending"]:
            request["status"] = "completed"
            request["completed_at"] = datetime.now().isoformat()
        elif request["systems_processed"]:
            request["status"] = "partial"
        else:
            request["status"] = "not_connected"

        simulated = any(r.get("simulated") for r in results)
        self.deletion_log.append({
            "request_id": request_id,
            "subject_id": request["subject_id"],
            "systems_processed": sum(1 for r in results if r["deleted"]),
            "systems_not_connected": sum(1 for r in results if r["status"] == "not_connected"),
            "systems_failed": sum(1 for r in results if r["status"] == "failed"),
            "timestamp": datetime.now().isoformat(),
        })

        response = {
            "request_id": request_id,
            "status": request["status"],
            "systems_processed": len(request["systems_processed"]),
            "systems_remaining": len(request["systems_pending"]),
            "results": results,
            "simulated": simulated,
        }
        if simulated:
            response["note"] = SIMULATED_NOTE
        return response

    def verify_deletion(self, request_id: str) -> dict:
        """Check each system for data that is still there.

        ``fully_deleted`` is True only when every system has a verify handler
        and none of them still finds the subject.
        """
        if request_id not in self.deletion_requests:
            return {"error": "Request not found"}

        request = self.deletion_requests[request_id]
        verification = {
            "request_id": request_id,
            "subject_id": request["subject_id"],
            "verified_systems": [],
            "remaining_data": [],
            "unverified_systems": [],
        }

        for system in self.connected_systems:
            entry = {"system": system, "verified_at": datetime.now().isoformat()}
            verify = (self.handlers.get(system) or {}).get("verify")
            if verify is None:
                entry.update({"data_found": None, "status": "not_connected", "simulated": True,
                              "note": NOT_CONNECTED_NOTE})
                verification["unverified_systems"].append(system)
            else:
                try:
                    found = bool(verify(request["subject_id"], request["email"]))
                    entry.update({"data_found": found, "status": "data_found" if found else "verified_deleted",
                                  "simulated": False})
                    if found:
                        verification["remaining_data"].append(system)
                except Exception as exc:  # a broken connector must not hide the other systems
                    entry.update({"data_found": None, "status": "failed", "simulated": False, "error": str(exc)})
                    verification["unverified_systems"].append(system)
            verification["verified_systems"].append(entry)

        verification["fully_deleted"] = (
            len(self.connected_systems) > 0
            and not verification["remaining_data"]
            and not verification["unverified_systems"]
        )
        verification["simulated"] = any(e.get("simulated") for e in verification["verified_systems"])
        if verification["simulated"]:
            verification["note"] = SIMULATED_NOTE
        return verification

    def get_request(self, request_id: str) -> dict | None:
        return self.deletion_requests.get(request_id)

    def list_requests(self, status: str = None) -> list[dict]:
        requests = list(self.deletion_requests.values())
        if status:
            requests = [r for r in requests if r["status"] == status]
        return requests

    def get_stats(self) -> dict:
        statuses = [r["status"] for r in self.deletion_requests.values()]
        return {
            "total_requests": len(self.deletion_requests),
            "pending": statuses.count("pending"),
            "completed": statuses.count("completed"),
            "partial": statuses.count("partial"),
            "not_connected": statuses.count("not_connected"),
            "connected_systems": len(self.connected_systems),
            "systems_with_handler": sum(1 for s in self.connected_systems if s in self.handlers),
        }

    def add_system(self, system_name: str) -> dict:
        """Add a system name that requests have to reach. It counts as connected once a handler is registered."""
        if system_name not in self.connected_systems:
            self.connected_systems.append(system_name)
        return {"systems": self.connected_systems}

    def _delete_from_system(self, system: str, subject_id: str, email: str) -> dict:
        """Run the delete handler of one system. Without a handler nothing is deleted and nothing is claimed."""
        entry = {
            "system": system,
            "subject_id": subject_id,
            "timestamp": datetime.now().isoformat(),
        }
        delete = (self.handlers.get(system) or {}).get("delete")
        if delete is None:
            entry.update({"deleted": False, "records_removed": 0, "status": "not_connected",
                          "simulated": True, "note": NOT_CONNECTED_NOTE})
            return entry
        try:
            removed = delete(subject_id, email)
            removed = int(removed) if removed is not None and not isinstance(removed, bool) else int(bool(removed))
            entry.update({"deleted": True, "records_removed": removed, "status": "deleted", "simulated": False})
        except Exception as exc:  # report the failure instead of claiming a deletion
            entry.update({"deleted": False, "records_removed": 0, "status": "failed",
                          "simulated": False, "error": str(exc)})
        return entry
