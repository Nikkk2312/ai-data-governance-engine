"""DSAR (data subject request) handling for one data frame.

Access, deletion and portability requests are handled. Rectification and
restriction requests are recorded, but nothing in this module acts on them.

A deletion removes the subject's rows from the data frame that is passed in
and from nothing else. Other copies of the data (the original upload, older
exports, other lists) are not touched. This manager keeps the subject's
email in one place only, the request record, until ``redact_subject`` is
called. The audit log holds a masked email and the request id.
"""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime

import pandas as pd

from engine.columns import text

DELETION_NOTE = (
    "Rows were removed from the data frame passed in and from nothing else. Other copies of "
    "the data are not touched. The request record keeps the subject email until "
    "redact_subject is called."
)

# Common other names for the request types.
_TYPE_ALIASES = {
    "delete": "deletion", "erasure": "deletion", "erase": "deletion", "removal": "deletion",
    "remove": "deletion", "right_to_be_forgotten": "deletion", "forget": "deletion",
    "export": "portability", "correction": "rectification", "rectify": "rectification",
    "restrict": "restriction", "subject_access": "access",
}


def _mask_email(email: str) -> str:
    """Keep the first letter and the domain: "a***@northwind.example"."""
    if "@" not in email:
        return "***" if email else ""
    local, domain = email.rsplit("@", 1)
    return f"{local[:1]}***@{domain}"


def _is_email_holder(col) -> bool:
    """True for a column that can hold an email address (raw, cleaned or a list of them)."""
    lower = str(col).lower()
    return "email" in lower or "e-mail" in lower or lower == "mail"


def _cell_has_email(value, email: str) -> bool:
    """True when the cell is this email, or a list of emails that includes it."""
    if isinstance(value, (list, tuple, set)):
        return any(_cell_has_email(item, email) for item in value)
    cell = text(value).lower()
    if not cell:
        return False
    return cell == email or email in re.split(r"[;,|\s]+", cell)


def _subject_rows(df: pd.DataFrame, email: str) -> tuple[pd.Series, list]:
    """Mask of the rows that hold this email in any email column, and the columns checked."""
    mask = pd.Series(False, index=df.index)
    checked = []
    for position, col in enumerate(df.columns):
        if not _is_email_holder(col):
            continue
        checked.append(col)
        values = df.iloc[:, position]
        mask = mask | values.map(lambda v: _cell_has_email(v, email)).astype(bool)
    return mask, checked


class DSARRequest:
    """A data subject access/deletion request."""

    TYPES = ["access", "deletion", "rectification", "portability", "restriction"]
    STATUSES = ["pending", "in_progress", "completed", "rejected"]
    # Request types this module can act on. The others are recorded only.
    HANDLED_TYPES = ["access", "deletion", "portability"]

    def __init__(self, subject_email: str, request_type: str, reason: str = ""):
        self.id = uuid.uuid4().hex[:12]
        self.subject_email = text(subject_email).lower()
        self.reason = reason
        self.status = "pending"
        self.error: str | None = None
        self.subject_redacted = False
        self.created_at = datetime.now().isoformat()
        self.completed_at: str | None = None
        self.result: dict | None = None

        wanted = text(request_type).lower().replace("-", "_").replace(" ", "_")
        wanted = _TYPE_ALIASES.get(wanted, wanted)
        if wanted in self.TYPES:
            self.request_type = wanted
        else:
            # An unknown type is never turned into another type. The request is rejected.
            self.request_type = wanted or "unknown"
            self.status = "rejected"
            self.error = f"Unknown request type {request_type!r}. Use one of: {', '.join(self.TYPES)}"

        if not self.subject_email and self.status != "rejected":
            self.status = "rejected"
            self.error = "No subject email given"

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
            "error": self.error,
            "handled": self.request_type in self.HANDLED_TYPES,
            "subject_redacted": self.subject_redacted,
        }


class DSARManager:
    """Keeps data subject requests and runs them against a data frame."""

    def __init__(self):
        self.requests: list[DSARRequest] = []
        self.audit_log: list[dict] = []

    def create_request(self, email: str, request_type: str,
                       reason: str = "") -> DSARRequest:
        """Record a request. An unknown type or a blank email gives a rejected request."""
        request = DSARRequest(email, request_type, reason)
        self.requests.append(request)
        self._log("request_created" if request.status != "rejected" else "request_rejected",
                  request.id, request.subject_email)
        return request

    def _ready(self, request_id: str, wanted_type: str) -> tuple[DSARRequest | None, dict | None]:
        """The request when it can be run as ``wanted_type``, else an error result."""
        req = self._find_request(request_id)
        if not req:
            return None, {"error": "Request not found"}
        if req.status == "rejected":
            return None, {"error": f"Request was rejected: {req.error or 'no reason recorded'}"}
        if req.request_type != wanted_type:
            return None, {"error": f"Request {request_id} is a {req.request_type} request, "
                                   f"not a {wanted_type} request"}
        if req.subject_redacted or not req.subject_email:
            return None, {"error": "The subject email of this request is no longer stored"}
        return req, None

    def process_access_request(self, request_id: str,
                               df: pd.DataFrame) -> dict:
        """Process an access request: find all rows for the subject in this data frame."""
        req, problem = self._ready(request_id, "access")
        if problem:
            return problem

        email = req.subject_email
        mask, checked = _subject_rows(df, email)
        if not checked:
            return {"error": "No email column found in this data", "records_found": 0}
        matches = df[mask.to_numpy(dtype=bool)]

        result = {
            "records_found": len(matches),
            "fields_with_data": list(matches.columns),
            "data": json.loads(matches.to_json(orient="records", default_handler=str)),
            "email_columns_checked": [str(c) for c in checked],
        }

        req.status = "completed"
        req.completed_at = datetime.now().isoformat()
        req.result = {"records_found": len(matches)}
        self._log("access_completed", request_id, email)

        return result

    def process_deletion_request(self, request_id: str,
                                 df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        """Process a deletion request: remove the subject's rows from this data frame.

        Only a request of type "deletion" that was not rejected can delete.
        Nothing outside the frame passed in is changed.
        """
        req, problem = self._ready(request_id, "deletion")
        if problem:
            return df, {**problem, "records_deleted": 0, "remaining_records": len(df)}

        email = req.subject_email
        mask, checked = _subject_rows(df, email)
        if not checked:
            return df, {"error": "No email column found in this data",
                        "records_deleted": 0, "remaining_records": len(df)}

        hit = mask.to_numpy(dtype=bool)
        removed = int(hit.sum())
        df = df[~hit].copy()

        result = {
            "records_deleted": removed,
            "remaining_records": len(df),
            "email_columns_checked": [str(c) for c in checked],
            "scope": "data_frame_only",
            "note": DELETION_NOTE,
        }

        req.status = "completed"
        req.completed_at = datetime.now().isoformat()
        req.result = result
        self._log("deletion_completed", request_id, email)

        return df, result

    def process_portability_request(self, request_id: str,
                                    df: pd.DataFrame) -> dict:
        """Process a portability request: export the subject's rows as JSON records."""
        req, problem = self._ready(request_id, "portability")
        if problem:
            return problem

        email = req.subject_email
        mask, checked = _subject_rows(df, email)
        if not checked:
            return {"error": "No email column found in this data"}
        matches = df[mask.to_numpy(dtype=bool)]

        # Export in portable format
        portable = {
            "subject": email,
            "exported_at": datetime.now().isoformat(),
            "format": "JSON",
            "records": json.loads(matches.to_json(orient="records", default_handler=str)),
            "schema": {str(col): str(dtype) for col, dtype in matches.dtypes.items()},
        }

        req.status = "completed"
        req.completed_at = datetime.now().isoformat()
        req.result = {"records_exported": len(matches)}
        self._log("portability_completed", request_id, email)

        return portable

    def redact_subject(self, request_id: str) -> dict:
        """Replace the subject email on a request with its masked form.

        Use this once a deletion has been run on every data set it applies
        to. After it the request can no longer be run.
        """
        req = self._find_request(request_id)
        if not req:
            return {"error": "Request not found"}
        if not req.subject_redacted:
            req.subject_email = _mask_email(req.subject_email)
            req.subject_redacted = True
            self.audit_log.append({
                "action": "subject_redacted",
                "request_id": request_id,
                "subject": req.subject_email,
                "timestamp": datetime.now().isoformat(),
            })
        return {"request_id": request_id, "subject_redacted": True, "subject_email": req.subject_email}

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
            "handled_types": list(DSARRequest.HANDLED_TYPES),
        }

    def _find_request(self, request_id: str) -> DSARRequest | None:
        for r in self.requests:
            if r.id == request_id:
                return r
        return None

    def _log(self, action: str, request_id: str, email: str):
        # The audit log never holds the plain email: the request id links back to the request.
        self.audit_log.append({
            "action": action,
            "request_id": request_id,
            "subject": _mask_email(text(email).lower()),
            "timestamp": datetime.now().isoformat(),
        })
