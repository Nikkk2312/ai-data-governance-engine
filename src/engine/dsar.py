"""DSAR (Data Subject Access Request) automation — GDPR/CCPA compliance."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime

import pandas as pd


class DSARRequest:
    """A data subject access/deletion request."""

    TYPES = ["access", "deletion", "rectification", "portability", "restriction"]
    STATUSES = ["pending", "in_progress", "completed", "rejected"]

    def __init__(self, subject_email: str, request_type: str, reason: str = ""):
        self.id = hashlib.md5(f"{subject_email}-{datetime.now().isoformat()}".encode()).hexdigest()[:12]
        self.subject_email = subject_email.lower().strip()
        self.request_type = request_type if request_type in self.TYPES else "access"
        self.reason = reason
        self.status = "pending"
        self.created_at = datetime.now().isoformat()
        self.completed_at: str | None = None
        self.result: dict | None = None

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "subject_email": self.subject_email,
            "type": self.request_type,
            "reason": self.reason,
            "status": self.status,
            "created_at": self.created_at,
            "completed_at": self.completed_at,
            "result": self.result,
        }


class DSARManager:
    """Manages DSAR requests and automates responses."""

    def __init__(self):
        self.requests: list[DSARRequest] = []
        self.audit_log: list[dict] = []

    def create_request(self, email: str, request_type: str,
                       reason: str = "") -> DSARRequest:
        request = DSARRequest(email, request_type, reason)
        self.requests.append(request)
        self._log("request_created", request.id, email)
        return request

    def process_access_request(self, request_id: str,
                               df: pd.DataFrame) -> dict:
        """Process an access request — find all data for the subject."""
        req = self._find_request(request_id)
        if not req:
            return {"error": "Request not found"}

        req.status = "in_progress"
        email = req.subject_email

        # Find all records containing this email
        matches = pd.DataFrame()
        for col in df.columns:
            if "email" in col.lower():
                mask = df[col].astype(str).str.lower().str.strip() == email
                matches = pd.concat([matches, df[mask]])

        matches = matches.drop_duplicates()

        result = {
            "records_found": len(matches),
            "fields_with_data": list(matches.columns),
            "data": json.loads(matches.to_json(orient="records", default_handler=str)),
        }

        req.status = "completed"
        req.completed_at = datetime.now().isoformat()
        req.result = {"records_found": len(matches)}
        self._log("access_completed", request_id, email)

        return result

    def process_deletion_request(self, request_id: str,
                                 df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        """Process a deletion request — remove all data for the subject."""
        req = self._find_request(request_id)
        if not req:
            return df, {"error": "Request not found"}

        req.status = "in_progress"
        email = req.subject_email
        df = df.copy()

        # Find and remove records
        removed = 0
        for col in df.columns:
            if "email" in col.lower():
                mask = df[col].astype(str).str.lower().str.strip() == email
                removed += int(mask.sum())
                df = df[~mask]

        result = {
            "records_deleted": removed,
            "remaining_records": len(df),
        }

        req.status = "completed"
        req.completed_at = datetime.now().isoformat()
        req.result = result
        self._log("deletion_completed", request_id, email)

        return df, result

    def process_portability_request(self, request_id: str,
                                    df: pd.DataFrame) -> dict:
        """Process a portability request — export data in machine-readable format."""
        req = self._find_request(request_id)
        if not req:
            return {"error": "Request not found"}

        req.status = "in_progress"
        email = req.subject_email

        # Find records
        matches = pd.DataFrame()
        for col in df.columns:
            if "email" in col.lower():
                mask = df[col].astype(str).str.lower().str.strip() == email
                matches = pd.concat([matches, df[mask]])

        matches = matches.drop_duplicates()

        # Export in portable format
        portable = {
            "subject": email,
            "exported_at": datetime.now().isoformat(),
            "format": "JSON",
            "records": json.loads(matches.to_json(orient="records", default_handler=str)),
            "schema": {col: str(matches[col].dtype) for col in matches.columns},
        }

        req.status = "completed"
        req.completed_at = datetime.now().isoformat()
        req.result = {"records_exported": len(matches)}
        self._log("portability_completed", request_id, email)

        return portable

    def list_requests(self, status: str = None) -> list[dict]:
        if status:
            return [r.to_dict() for r in self.requests if r.status == status]
        return [r.to_dict() for r in self.requests]

    def get_stats(self) -> dict:
        by_status = {}
        by_type = {}
        for r in self.requests:
            by_status[r.status] = by_status.get(r.status, 0) + 1
            by_type[r.request_type] = by_type.get(r.request_type, 0) + 1

        return {
            "total_requests": len(self.requests),
            "by_status": by_status,
            "by_type": by_type,
            "audit_entries": len(self.audit_log),
        }

    def _find_request(self, request_id: str) -> DSARRequest | None:
        for r in self.requests:
            if r.id == request_id:
                return r
        return None

    def _log(self, action: str, request_id: str, email: str):
        self.audit_log.append({
            "action": action,
            "request_id": request_id,
            "subject": email,
            "timestamp": datetime.now().isoformat(),
        })
