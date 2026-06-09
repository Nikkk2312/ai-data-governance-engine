"""Right to deletion — GDPR Article 17 erasure across all systems."""

from __future__ import annotations

from datetime import datetime


class RightToDeletionManager:
    """Manages right-to-deletion requests across connected systems."""

    def __init__(self):
        self.deletion_requests: dict[str, dict] = {}
        self.deletion_log: list[dict] = []
        self.connected_systems: list[str] = [
            "primary_database", "enrichment_cache", "identity_graph",
            "audit_log", "analytics", "email_system", "crm",
        ]

    def submit_request(self, subject_id: str, email: str = "",
                       reason: str = "gdpr_article_17",
                       requested_by: str = "data_subject") -> dict:
        """Submit a right-to-deletion request."""
        request_id = f"del_{datetime.now().strftime('%Y%m%d%H%M%S')}_{subject_id[:8]}"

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
        """Process a deletion request across all systems."""
        if request_id not in self.deletion_requests:
            return {"error": "Request not found"}

        request = self.deletion_requests[request_id]
        if request["status"] == "completed":
            return {"error": "Already completed"}

        results = []
        for system in request["systems_pending"][:]:
            result = self._delete_from_system(system, request["subject_id"], request["email"])
            results.append(result)
            request["systems_processed"].append(system)
            request["systems_pending"].remove(system)

        if not request["systems_pending"]:
            request["status"] = "completed"
            request["completed_at"] = datetime.now().isoformat()
        else:
            request["status"] = "partial"

        self.deletion_log.append({
            "request_id": request_id,
            "subject_id": request["subject_id"],
            "systems_processed": len(results),
            "timestamp": datetime.now().isoformat(),
        })

        return {
            "request_id": request_id,
            "status": request["status"],
            "systems_processed": len(request["systems_processed"]),
            "systems_remaining": len(request["systems_pending"]),
            "results": results,
        }

    def verify_deletion(self, request_id: str) -> dict:
        """Verify that deletion was completed across all systems."""
        if request_id not in self.deletion_requests:
            return {"error": "Request not found"}

        request = self.deletion_requests[request_id]
        verification = {
            "request_id": request_id,
            "subject_id": request["subject_id"],
            "verified_systems": [],
            "remaining_data": [],
        }

        for system in self.connected_systems:
            # Simulate verification
            verification["verified_systems"].append({
                "system": system,
                "data_found": False,
                "verified_at": datetime.now().isoformat(),
            })

        verification["fully_deleted"] = len(verification["remaining_data"]) == 0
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
            "connected_systems": len(self.connected_systems),
        }

    def add_system(self, system_name: str) -> dict:
        """Register a connected system for deletion propagation."""
        if system_name not in self.connected_systems:
            self.connected_systems.append(system_name)
        return {"systems": self.connected_systems}

    def _delete_from_system(self, system: str, subject_id: str, email: str) -> dict:
        """Simulate deletion from a system."""
        return {
            "system": system,
            "subject_id": subject_id,
            "deleted": True,
            "records_removed": 1,
            "timestamp": datetime.now().isoformat(),
        }
