"""MCP (Model Context Protocol) server: expose the governance engine as a tool for AI agents.

This lets an MCP client (an AI assistant or agent) call the engine to validate,
normalise, score, deduplicate and enrich records.

Run: python -m engine.mcp_server
Protocol: JSON-RPC 2.0 over stdin/stdout, one message per line (MCP stdio transport)

The server keeps nothing between calls. Tools that compare against a list
(check_duplicate, check_suppression) take that list as an argument, or read the
file named by FORGE_SUPPRESSION_FILE, and say plainly when they had nothing to
compare against.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import pandas as pd


# MCP Protocol constants
MCP_VERSION = "2024-11-05"

TOOLS = [
    {
        "name": "validate_email",
        "description": "Validate an email address: syntax, MX records, disposable and role-based detection, deliverability score",
        "inputSchema": {
            "type": "object",
            "properties": {
                "email": {"type": "string", "description": "Email address to validate"}
            },
            "required": ["email"],
        },
    },
    {
        "name": "normalize_record",
        "description": "Normalize a contact or lead record: clean email, phone, company name, job title, country",
        "inputSchema": {
            "type": "object",
            "properties": {
                "email": {"type": "string"},
                "first_name": {"type": "string"},
                "last_name": {"type": "string"},
                "company": {"type": "string"},
                "title": {"type": "string"},
                "phone": {"type": "string"},
                "country": {"type": "string"},
                "website": {"type": "string"},
            },
            "required": [],
        },
    },
    {
        "name": "score_lead",
        "description": "Score a lead for ICP fit and data quality: returns score 0-100, tier A/B/C/D, and breakdown",
        "inputSchema": {
            "type": "object",
            "properties": {
                "email": {"type": "string"},
                "first_name": {"type": "string"},
                "last_name": {"type": "string"},
                "company": {"type": "string"},
                "title": {"type": "string"},
                "industry": {"type": "string"},
                "employee_count": {"type": "integer"},
                "country": {"type": "string"},
            },
            "required": ["email"],
        },
    },
    {
        "name": "check_duplicate",
        "description": "Check if a record is a likely duplicate of any record in a reference list you pass in",
        "inputSchema": {
            "type": "object",
            "properties": {
                "email": {"type": "string", "description": "Email to check"},
                "first_name": {"type": "string"},
                "last_name": {"type": "string"},
                "company": {"type": "string"},
                "reference_records": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": "The records to compare against (same field names). Without it nothing is compared.",
                },
            },
            "required": ["email"],
        },
    },
    {
        "name": "detect_pii",
        "description": "Detect PII (Personally Identifiable Information) fields in a record and flag compliance risks",
        "inputSchema": {
            "type": "object",
            "properties": {
                "record": {
                    "type": "object",
                    "description": "Key-value pairs of the record to scan for PII",
                },
            },
            "required": ["record"],
        },
    },
    {
        "name": "enrich_company",
        "description": "Enrich a company with tech stack, DNS info, and public data from website",
        "inputSchema": {
            "type": "object",
            "properties": {
                "domain": {"type": "string", "description": "Company domain to enrich"},
                "company_name": {"type": "string"},
            },
            "required": ["domain"],
        },
    },
    {
        "name": "health_score",
        "description": "Compute a data health score (0-100, A-F grade) for a set of records",
        "inputSchema": {
            "type": "object",
            "properties": {
                "records": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": "Array of records to assess",
                },
            },
            "required": ["records"],
        },
    },
    {
        "name": "check_suppression",
        "description": "Check if an email is on a suppression list (bounces, opt-outs, complaints) that you pass in or name in FORGE_SUPPRESSION_FILE",
        "inputSchema": {
            "type": "object",
            "properties": {
                "email": {"type": "string", "description": "Email to check"},
                "suppression_list": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Suppressed email addresses or whole domains. Without it, the file named by FORGE_SUPPRESSION_FILE is used.",
                },
            },
            "required": ["email"],
        },
    },
]


def handle_initialize(params: dict) -> dict:
    """Handle the initialize request."""
    return {
        "protocolVersion": MCP_VERSION,
        "capabilities": {
            "tools": {"listChanged": False},
        },
        "serverInfo": {
            "name": "ai-data-governance-engine",
            "version": "1.0.0",
        },
    }


def handle_tools_list(params: dict) -> dict:
    """Return available tools."""
    return {"tools": TOOLS}


def _jsonable(value):
    """Make a result safe for strict JSON: no NaN, no numpy or pandas scalar types."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return None if math.isnan(value) or math.isinf(value) else value
    if hasattr(value, "item"):  # numpy scalar
        try:
            return _jsonable(value.item())
        except (ValueError, TypeError):
            return str(value)
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return str(value)


_TOOL_FUNCTIONS = {}


def handle_tool_call(params: dict) -> dict:
    """Execute a tool call."""
    params = params if isinstance(params, dict) else {}
    tool_name = params.get("name")
    arguments = params.get("arguments") or {}

    if tool_name not in _TOOL_FUNCTIONS:
        return {"content": [{"type": "text", "text": f"Unknown tool: {tool_name}"}], "isError": True}
    if not isinstance(arguments, dict):
        return {"content": [{"type": "text", "text": "Error: 'arguments' must be an object"}], "isError": True}

    spec = next(t for t in TOOLS if t["name"] == tool_name)
    missing = [name for name in spec["inputSchema"].get("required", []) if arguments.get(name) in (None, "")]
    if missing:
        return {"content": [{"type": "text", "text": "Error: missing required argument(s): " + ", ".join(missing)}],
                "isError": True}

    try:
        result = _TOOL_FUNCTIONS[tool_name](arguments)
        return {"content": [{"type": "text", "text": json.dumps(_jsonable(result), indent=2)}]}
    except Exception as e:
        return {"content": [{"type": "text", "text": f"Error: {str(e)}"}], "isError": True}


def _tool_validate_email(args: dict) -> dict:
    """Validate an email."""
    from engine.validate import validate_single_email
    return validate_single_email(str(args.get("email", "")))


def _tool_normalize_record(args: dict) -> dict:
    """Normalize a record."""
    from engine.config import load_config
    from engine.normalize import normalize_dataframe
    from engine.phone import normalize_phones_in_dataframe
    df = pd.DataFrame([args])
    result = normalize_dataframe(df, load_config())
    result = normalize_phones_in_dataframe(result)
    return result.to_dict(orient="records")[0]


def _tool_score_lead(args: dict) -> dict:
    """Score a lead."""
    from engine.scoring_models import create_gtm_scoring_model
    model = create_gtm_scoring_model()
    return model.score_record(args)


def _tool_check_duplicate(args: dict) -> dict:
    """Compare one record against a reference list with the same rules the pipeline uses."""
    from engine.config import load_config
    from engine.dedupe import deduplicate
    from engine.normalize import normalize_dataframe

    record = {k: v for k, v in args.items() if k != "reference_records"}
    reference = args.get("reference_records")
    if not isinstance(reference, list) or not reference:
        return {
            "email": args.get("email"),
            "checked": False,
            "is_potential_duplicate": None,
            "matches": [],
            "message": "Nothing to compare against. Pass the list to check in 'reference_records'. "
                       "This server keeps no data between calls.",
        }
    reference = [r for r in reference if isinstance(r, dict)]
    config = load_config()
    df = pd.DataFrame([record] + reference)
    df = normalize_dataframe(df, config)
    df["_position"] = range(len(df))  # 0 is the record being checked
    merged, stats = deduplicate(df, config)

    matches = []
    survivors = set(merged["_position"].tolist())
    for pair in stats.get("review_queue", []):
        a, b = pair["record_a"], pair["record_b"]
        positions = (str(a.get("_position")), str(b.get("_position")))
        if "0" in positions:
            other = b if positions[0] == "0" else a
            matches.append({"confidence": pair["similarity"], "decision": "needs_review", "reason": pair["reason"],
                            "record": {k: v for k, v in other.items() if k != "_position"}})
    merged_away = 0 not in survivors
    merged_into = None
    if merged_away or int(merged.loc[merged["_position"] == 0, "merged_records"].iloc[0]
                          if not merged_away and "merged_records" in merged.columns else 1) > 1:
        # The record was folded together with at least one reference record
        merged_into = "the record was merged with a reference record under the automatic rules"
        matches.insert(0, {"confidence": 100.0, "decision": "auto_merge", "reason": merged_into})
    return {
        "email": args.get("email"),
        "checked": True,
        "reference_records_compared": len(reference),
        "is_potential_duplicate": bool(matches),
        "matches": matches,
        "message": "Likely duplicate found" if matches else "No duplicate found in the reference list",
    }


def _tool_detect_pii(args: dict) -> dict:
    """Detect PII in a record."""
    from engine.compliance import detect_pii_columns
    record = args.get("record", {})
    if not isinstance(record, dict) or not record:
        raise ValueError("'record' must be an object with at least one field")
    df = pd.DataFrame([record])
    pii_cols = detect_pii_columns(df)
    severities = {str(item.get("pii_severity", "")).lower() for item in pii_cols}
    if "high" in severities:
        risk_level = "high"      # an identity number, card number or similar is present
    elif "medium" in severities:
        risk_level = "medium"
    elif pii_cols:
        risk_level = "low"
    else:
        risk_level = "none"
    return {
        "pii_fields_detected": pii_cols,
        "pii_count": len(pii_cols),
        "risk_level": risk_level,
        "note": "Screening by field name and value pattern. Not legal advice.",
    }


def _tool_enrich_company(args: dict) -> dict:
    """Enrich a company from its domain."""
    from engine.enrich import enrich_single_domain
    return enrich_single_domain(str(args.get("domain", "")), company_name=args.get("company_name"))


def _tool_health_score(args: dict) -> dict:
    """Compute health score."""
    from engine.health import compute_health_score
    records = args.get("records", [])
    if not isinstance(records, list) or not records:
        raise ValueError("'records' must be a non-empty array of objects")
    df = pd.DataFrame([r for r in records if isinstance(r, dict)])
    return compute_health_score(df)


def _load_suppression_file() -> tuple[set[str] | None, str | None]:
    """Read FORGE_SUPPRESSION_FILE: one address or domain per line, or a CSV whose first column holds them."""
    name = os.environ.get("FORGE_SUPPRESSION_FILE")
    if not name:
        return None, None
    path = Path(name)
    if not path.exists():
        raise ValueError(f"FORGE_SUPPRESSION_FILE points to a file that does not exist: {path}")
    entries = set()
    for line in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        first = line.split(",")[0].strip().strip('"').lower()
        if first and first not in ("email", "address", "domain"):
            entries.add(first)
    return entries, str(path)


def _tool_check_suppression(args: dict) -> dict:
    """Check an address against a suppression list passed in, or the file named in the environment."""
    email = str(args.get("email", "")).strip().lower()
    supplied = args.get("suppression_list")
    source = None
    entries: set[str] | None = None
    if isinstance(supplied, list) and supplied:
        entries = {str(item).strip().lower() for item in supplied if str(item).strip()}
        source = "suppression_list argument"
    else:
        entries, source = _load_suppression_file()

    if entries is None:
        return {
            "email": email,
            "checked": False,
            "is_suppressed": None,
            "reason": None,
            "message": "No suppression list to check. Pass 'suppression_list', or set FORGE_SUPPRESSION_FILE "
                       "to a file with one address or domain per line. This server keeps no data between calls.",
        }
    domain = email.rsplit("@", 1)[-1] if "@" in email else ""
    if email in entries:
        hit = "address is on the list"
    elif domain and (domain in entries or f"@{domain}" in entries):
        hit = "whole domain is on the list"
    else:
        hit = None
    return {
        "email": email,
        "checked": True,
        "is_suppressed": hit is not None,
        "reason": hit,
        "source": source,
        "entries_checked": len(entries),
        "message": "Suppressed: do not send" if hit else "Not on the suppression list",
    }


_TOOL_FUNCTIONS.update({
    "validate_email": _tool_validate_email,
    "normalize_record": _tool_normalize_record,
    "score_lead": _tool_score_lead,
    "check_duplicate": _tool_check_duplicate,
    "detect_pii": _tool_detect_pii,
    "enrich_company": _tool_enrich_company,
    "health_score": _tool_health_score,
    "check_suppression": _tool_check_suppression,
})


def handle_message(request) -> dict | None:
    """Answer one JSON-RPC message. Returns None when no reply is due (a notification)."""
    if not isinstance(request, dict):
        return {"jsonrpc": "2.0", "id": None,
                "error": {"code": -32600, "message": "Invalid request: expected a JSON object"}}

    method = request.get("method")
    params = request.get("params") or {}
    request_id = request.get("id")
    is_notification = "id" not in request

    if not isinstance(method, str):
        return None if is_notification else {
            "jsonrpc": "2.0", "id": request_id,
            "error": {"code": -32600, "message": "Invalid request: 'method' is missing"}}
    if not isinstance(params, dict):
        return None if is_notification else {
            "jsonrpc": "2.0", "id": request_id,
            "error": {"code": -32602, "message": "Invalid params: expected an object"}}

    if method == "initialize":
        result = handle_initialize(params)
    elif method == "tools/list":
        result = handle_tools_list(params)
    elif method == "tools/call":
        result = handle_tool_call(params)
    elif method == "ping":
        result = {}
    elif method.startswith("notifications/"):
        return None  # No response needed for notifications
    else:
        return None if is_notification else {
            "jsonrpc": "2.0", "id": request_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"}}

    if is_notification:
        return None
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def main():
    """Run the MCP server: reads JSON-RPC from stdin, writes to stdout."""
    for stream in (sys.stdin, sys.stdout):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.stderr.write("AI Data Governance Engine MCP Server starting...\n")

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue

        try:
            request = json.loads(line)
        except json.JSONDecodeError:
            response = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error: not valid JSON"}}
        else:
            response = handle_message(request)

        if response is not None:
            sys.stdout.write(json.dumps(response) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
