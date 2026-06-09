"""Compliance audit trail — track all PII access and processing."""

from __future__ import annotations

from datetime import datetime
from collections import defaultdict


class ComplianceAuditTrail:
    """Tracks all access to and processing of personal data for compliance."""

    def __init__(self):
        self.events: list[dict] = []
        self.access_log: list[dict] = []
        self.processing_log: list[dict] = []
        self.data_subjects: dict[str, dict] = {}  # subject_id -> metadata
        self.retention_violations: list[dict] = []

    def log_access(self, user: str, action: str, resource: str,
                   subject_id: str = None, fields_accessed: list[str] = None,
                   purpose: str = "", legal_basis: str = "") -> dict:
        """Log PII access event."""
        event = {
            "type": "access",
            "user": user,
            "action": action,
            "resource": resource,
            "subject_id": subject_id,
            "fields_accessed": fields_accessed or [],
            "purpose": purpose,
            "legal_basis": legal_basis,
            "timestamp": datetime.now().isoformat(),
            "ip_address": "",
        }
        self.events.append(event)
        self.access_log.append(event)

        # Track per data subject
        if subject_id:
            if subject_id not in self.data_subjects:
                self.data_subjects[subject_id] = {
                    "first_processed": event["timestamp"],
                    "last_accessed": event["timestamp"],
                    "access_count": 0,
                    "processors": set(),
                }
            self.data_subjects[subject_id]["last_accessed"] = event["timestamp"]
            self.data_subjects[subject_id]["access_count"] += 1
            self.data_subjects[subject_id]["processors"].add(user)

        return event

    def log_processing(self, user: str, processing_type: str, records: int,
                       purpose: str, legal_basis: str,
                       data_categories: list[str] = None) -> dict:
        """Log data processing activity."""
        event = {
            "type": "processing",
            "user": user,
            "processing_type": processing_type,
            "records_affected": records,
            "purpose": purpose,
            "legal_basis": legal_basis,
            "data_categories": data_categories or [],
            "timestamp": datetime.now().isoformat(),
        }
        self.events.append(event)
        self.processing_log.append(event)
        return event

    def log_export(self, user: str, destination: str, records: int,
                   fields: list[str] = None, purpose: str = "") -> dict:
        """Log data export event."""
        event = {
            "type": "export",
            "user": user,
            "destination": destination,
            "records_exported": records,
            "fields_exported": fields or [],
            "purpose": purpose,
            "timestamp": datetime.now().isoformat(),
        }
        self.events.append(event)
        return event

    def log_deletion(self, user: str, subject_id: str, reason: str,
                     fields_deleted: list[str] = None) -> dict:
        """Log data deletion event."""
        event = {
            "type": "deletion",
            "user": user,
            "subject_id": subject_id,
            "reason": reason,
            "fields_deleted": fields_deleted or ["all"],
            "timestamp": datetime.now().isoformat(),
        }
        self.events.append(event)
        return event

    def log_consent_change(self, subject_id: str, consent_type: str,
                           new_status: bool, method: str = "web_form") -> dict:
        """Log consent change event."""
        event = {
            "type": "consent_change",
            "subject_id": subject_id,
            "consent_type": consent_type,
            "new_status": new_status,
            "method": method,
            "timestamp": datetime.now().isoformat(),
        }
        self.events.append(event)
        return event

    def get_subject_history(self, subject_id: str) -> dict:
        """Get complete audit history for a data subject."""
        subject_events = [e for e in self.events if e.get("subject_id") == subject_id]
        return {
            "subject_id": subject_id,
            "total_events": len(subject_events),
            "events": subject_events,
            "metadata": self.data_subjects.get(subject_id, {}),
        }

    def get_processing_register(self) -> list[dict]:
        """Get GDPR Article 30 processing register."""
        # Group processing activities
        activities = defaultdict(lambda: {
            "count": 0, "total_records": 0, "legal_bases": set(),
            "purposes": set(), "data_categories": set()
        })

        for event in self.processing_log:
            key = event["processing_type"]
            activities[key]["count"] += 1
            activities[key]["total_records"] += event["records_affected"]
            activities[key]["legal_bases"].add(event["legal_basis"])
            activities[key]["purposes"].add(event["purpose"])
            for cat in event.get("data_categories", []):
                activities[key]["data_categories"].add(cat)

        return [
            {
                "activity": key,
                "executions": data["count"],
                "total_records_processed": data["total_records"],
                "legal_bases": list(data["legal_bases"]),
                "purposes": list(data["purposes"]),
                "data_categories": list(data["data_categories"]),
            }
            for key, data in activities.items()
        ]

    def generate_compliance_report(self, period_days: int = 30) -> dict:
        """Generate compliance report for a time period."""
        cutoff = datetime.now().isoformat()  # simplified: all events

        total_events = len(self.events)
        by_type = defaultdict(int)
        by_user = defaultdict(int)
        pii_fields_accessed = defaultdict(int)

        for event in self.events:
            by_type[event["type"]] += 1
            by_user[event.get("user", "system")] += 1
            for field in event.get("fields_accessed", []):
                pii_fields_accessed[field] += 1

        return {
            "period_days": period_days,
            "total_events": total_events,
            "events_by_type": dict(by_type),
            "events_by_user": dict(by_user),
            "unique_data_subjects": len(self.data_subjects),
            "pii_fields_accessed": dict(pii_fields_accessed),
            "processing_register": self.get_processing_register(),
            "deletions": sum(1 for e in self.events if e["type"] == "deletion"),
            "exports": sum(1 for e in self.events if e["type"] == "export"),
            "consent_changes": sum(1 for e in self.events if e["type"] == "consent_change"),
            "retention_violations": len(self.retention_violations),
            "generated_at": datetime.now().isoformat(),
        }

    def check_retention_compliance(self, retention_days: int = 365) -> dict:
        """Check if any data subjects have exceeded retention period."""
        violations = []
        now = datetime.now()

        for subject_id, meta in self.data_subjects.items():
            first = datetime.fromisoformat(meta["first_processed"])
            days_held = (now - first).days
            if days_held > retention_days:
                violations.append({
                    "subject_id": subject_id,
                    "days_held": days_held,
                    "retention_limit": retention_days,
                    "exceeded_by_days": days_held - retention_days,
                })

        self.retention_violations = violations
        return {
            "checked": len(self.data_subjects),
            "violations": len(violations),
            "violation_details": violations[:20],
        }

    def get_stats(self) -> dict:
        return {
            "total_events": len(self.events),
            "access_events": len(self.access_log),
            "processing_events": len(self.processing_log),
            "data_subjects_tracked": len(self.data_subjects),
            "retention_violations": len(self.retention_violations),
        }

    def search_events(self, user: str = None, event_type: str = None,
                      subject_id: str = None, limit: int = 50) -> list[dict]:
        """Search audit events with filters."""
        results = self.events
        if user:
            results = [e for e in results if e.get("user") == user]
        if event_type:
            results = [e for e in results if e.get("type") == event_type]
        if subject_id:
            results = [e for e in results if e.get("subject_id") == subject_id]
        return results[-limit:]
