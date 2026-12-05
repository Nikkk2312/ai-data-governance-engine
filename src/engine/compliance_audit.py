"""Compliance audit trail: a log of personal-data events that callers report.

This module records what is passed to its log methods. It does not watch
the data, so anything that is not logged here is not in the trail. The log
lives in memory and is gone when the process stops.

Retention checks need to know when a subject's data was first collected.
Pass that date with ``collected_at`` (or ``register_subject``). Without it
the only date known is the first time the subject was logged in this
process, and the result says so.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta


def _as_list(value) -> list:
    """A list of values. One text value becomes a list of one, never a list of letters."""
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return list(value)
    return [value]


def _as_count(value) -> int:
    """A record count as a whole number. Missing or unreadable counts as 0."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0
    return int(number) if number == number and number not in (float("inf"), float("-inf")) else 0


def _as_datetime(value) -> datetime | None:
    """A naive local datetime from a datetime, a date or ISO text. None when it cannot be read."""
    if value is None:
        return None
    if isinstance(value, datetime):
        moment = value
    else:
        text = str(value).strip()
        if not text:
            return None
        try:
            moment = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
    if moment.tzinfo is not None:
        moment = moment.astimezone().replace(tzinfo=None)
    return moment


def _sorted(values) -> list:
    return sorted(values, key=str)


class ComplianceAuditTrail:
    """Keeps the access, processing, export, deletion and consent events that are logged to it."""

    def __init__(self):
        self.events: list[dict] = []
        self.access_log: list[dict] = []
        self.processing_log: list[dict] = []
        self.data_subjects: dict[str, dict] = {}  # subject_id -> metadata
        self.retention_violations: list[dict] = []

    def register_subject(self, subject_id: str, collected_at=None) -> dict:
        """Record a data subject and, when known, the date its data was first collected."""
        now = datetime.now().isoformat()
        meta = self.data_subjects.setdefault(subject_id, {
            "first_processed": now,
            "last_accessed": now,
            "access_count": 0,
            "processors": [],
            "collected_at": None,
        })
        moment = _as_datetime(collected_at)
        if moment is not None:
            meta["collected_at"] = moment.isoformat()
        return meta

    def log_access(self, user: str, action: str, resource: str,
                   subject_id: str = None, fields_accessed: list[str] = None,
                   purpose: str = "", legal_basis: str = "", collected_at=None,
                   ip_address: str = "") -> dict:
        """Log PII access event.

        ``collected_at`` is the date the subject's data was first collected.
        It is what the retention check measures from. ``ip_address`` is
        stored only when the caller passes it. This module never finds it
        out by itself, so it stays empty otherwise.
        """
        event = {
            "type": "access",
            "user": user,
            "action": action,
            "resource": resource,
            "subject_id": subject_id,
            "fields_accessed": _as_list(fields_accessed),
            "purpose": purpose,
            "legal_basis": legal_basis,
            "timestamp": datetime.now().isoformat(),
            "ip_address": str(ip_address) if ip_address else "",
        }
        self.events.append(event)
        self.access_log.append(event)

        # Track per data subject
        if subject_id:
            meta = self.register_subject(subject_id, collected_at)
            meta["last_accessed"] = event["timestamp"]
            meta["access_count"] += 1
            if user not in meta["processors"]:
                meta["processors"].append(user)

        return event

    def log_processing(self, user: str, processing_type: str, records: int,
                       purpose: str, legal_basis: str,
                       data_categories: list[str] = None) -> dict:
        """Log data processing activity."""
        event = {
            "type": "processing",
            "user": user,
            "processing_type": processing_type,
            "records_affected": _as_count(records),
            "purpose": purpose,
            "legal_basis": legal_basis,
            "data_categories": _as_list(data_categories),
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
            "records_exported": _as_count(records),
            "fields_exported": _as_list(fields),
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
            "fields_deleted": _as_list(fields_deleted) or ["all"],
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
        """Get the logged history for a data subject. The result is plain JSON data."""
        subject_events = [e for e in self.events if e.get("subject_id") == subject_id]
        meta = dict(self.data_subjects.get(subject_id, {}))
        if "processors" in meta:
            meta["processors"] = _sorted(meta["processors"])
        return {
            "subject_id": subject_id,
            "total_events": len(subject_events),
            "events": subject_events,
            "metadata": meta,
        }

    def get_processing_register(self, since: datetime = None) -> list[dict]:
        """Group the logged processing activities by type (a start for a GDPR Article 30 register).

        Only what was logged is listed. With ``since`` only later events count.
        """
        # Group processing activities
        activities = defaultdict(lambda: {
            "count": 0, "total_records": 0, "legal_bases": set(),
            "purposes": set(), "data_categories": set()
        })

        for event in self.processing_log:
            if since is not None and (_as_datetime(event.get("timestamp")) or datetime.min) < since:
                continue
            key = event["processing_type"]
            activities[key]["count"] += 1
            activities[key]["total_records"] += _as_count(event["records_affected"])
            activities[key]["legal_bases"].add(event["legal_basis"])
            activities[key]["purposes"].add(event["purpose"])
            for cat in _as_list(event.get("data_categories")):
                activities[key]["data_categories"].add(cat)

        return [
            {
                "activity": key,
                "executions": data["count"],
                "total_records_processed": data["total_records"],
                "legal_bases": _sorted(data["legal_bases"]),
                "purposes": _sorted(data["purposes"]),
                "data_categories": _sorted(data["data_categories"]),
            }
            for key, data in activities.items()
        ]

    def generate_compliance_report(self, period_days: int = 30) -> dict:
        """Generate a compliance report for the last ``period_days`` days.

        Only events logged in that window are counted. ``period_days=None``
        covers every logged event. A value that is not a positive number
        counts nothing and the report carries an "error".
        """
        now = datetime.now()
        error = None
        cutoff = None
        if period_days is None:
            events = list(self.events)
        else:
            try:
                days = float(period_days)
                if not days > 0:
                    raise ValueError
                cutoff = now - timedelta(days=days)
            except (TypeError, ValueError, OverflowError):
                error = f"period_days must be a positive number, got {period_days!r}"
                cutoff = now
            events = [e for e in self.events
                      if error is None and (_as_datetime(e.get("timestamp")) or datetime.min) >= cutoff]

        by_type = defaultdict(int)
        by_user = defaultdict(int)
        pii_fields_accessed = defaultdict(int)
        subjects = set()

        for event in events:
            by_type[event["type"]] += 1
            by_user[event.get("user", "system")] += 1
            for field in _as_list(event.get("fields_accessed")):
                pii_fields_accessed[field] += 1
            if event.get("subject_id"):
                subjects.add(event["subject_id"])

        report = {
            "period_days": period_days,
            "period_start": cutoff.isoformat() if cutoff is not None and error is None else None,
            "total_events": len(events),
            "all_time_events": len(self.events),
            "events_by_type": dict(by_type),
            "events_by_user": dict(by_user),
            "unique_data_subjects": len(subjects),
            "pii_fields_accessed": dict(pii_fields_accessed),
            "processing_register": [] if error else self.get_processing_register(since=cutoff),
            "deletions": by_type.get("deletion", 0),
            "exports": by_type.get("export", 0),
            "consent_changes": by_type.get("consent_change", 0),
            "retention_violations": len(self.retention_violations),
            "generated_at": now.isoformat(),
        }
        if error:
            report["error"] = error
        return report

    def check_retention_compliance(self, retention_days: int = 365, collected_dates: dict = None) -> dict:
        """Check if any data subjects have exceeded retention period.

        The age of a subject's data is measured from its collection date:
        ``collected_dates`` ({subject_id: date}) first, then the date given
        when the subject was logged. Where no collection date is known the
        first time the subject was logged in this process is used, which
        can only show data as old as the process itself. The result counts
        how many subjects were measured each way.
        """
        violations = []
        now = datetime.now()
        known = 0
        collected_dates = collected_dates or {}

        subject_ids = list(self.data_subjects)
        subject_ids += [sid for sid in collected_dates if sid not in self.data_subjects]

        for subject_id in subject_ids:
            meta = self.data_subjects.get(subject_id, {})
            collected = _as_datetime(collected_dates.get(subject_id)) or _as_datetime(meta.get("collected_at"))
            if collected is not None:
                known += 1
                first, basis = collected, "collection_date"
            else:
                first, basis = _as_datetime(meta.get("first_processed")), "first_logged_in_this_process"
            if first is None:
                continue
            days_held = (now - first).days
            if days_held > retention_days:
                violations.append({
                    "subject_id": subject_id,
                    "days_held": days_held,
                    "retention_limit": retention_days,
                    "exceeded_by_days": days_held - retention_days,
                    "measured_from": basis,
                })

        self.retention_violations = violations
        unknown = len(subject_ids) - known
        result = {
            "checked": len(subject_ids),
            "violations": len(violations),
            "violation_details": violations[:20],
            "subjects_with_collection_date": known,
            "subjects_without_collection_date": unknown,
        }
        if unknown:
            result["note"] = (
                f"{unknown} subject(s) have no collection date. They are measured from the first "
                "time they were logged in this process, so older data cannot be detected for them."
            )
        return result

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
