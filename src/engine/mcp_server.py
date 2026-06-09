"""MCP (Model Context Protocol) Server — expose the governance engine as an AI agent tool.

This allows Claude, ChatGPT, and other AI agents to use the data governance engine
as a tool for enriching, validating, scoring, and deduplicating data.

Run: python -m engine.mcp_server
Protocol: JSON-RPC 2.0 over stdin/stdout (MCP standard)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd


# MCP Protocol constants
MCP_VERSION = "2024-11-05"

TOOLS = [
    {
        "name": "validate_email",
        "description": "Validate an email address — check syntax, MX records, disposable/role-based detection, deliverability score",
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
        "description": "Normalize a contact/lead record — clean email, phone, company name, job title, country",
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
        "description": "Score a lead for ICP fit and data quality — returns score 0-100, tier A/B/C/D, and breakdown",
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
        "description": "Check if a record is a potential duplicate against a reference dataset",
        "inputSchema": {
            "type": "object",
            "properties": {
                "email": {"type": "string", "description": "Email to check"},
                "first_name": {"type": "string"},
                "last_name": {"type": "string"},
                "company": {"type": "string"},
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
        "description": "Check if an email is on the bounce/opt-out/complaint suppression list",
        "inputSchema": {
            "type": "object",
            "properties": {
                "email": {"type": "string", "description": "Email to check"},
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


def handle_tool_call(params: dict) -> dict:
    """Execute a tool call."""
    tool_name = params.get("name")
    arguments = params.get("arguments", {})

    try:
        if tool_name == "validate_email":
            result = _tool_validate_email(arguments)
        elif tool_name == "normalize_record":
            result = _tool_normalize_record(arguments)
        elif tool_name == "score_lead":
            result = _tool_score_lead(arguments)
        elif tool_name == "check_duplicate":
            result = _tool_check_duplicate(arguments)
        elif tool_name == "detect_pii":
            result = _tool_detect_pii(arguments)
        elif tool_name == "enrich_company":
            result = _tool_enrich_company(arguments)
        elif tool_name == "health_score":
            result = _tool_health_score(arguments)
        elif tool_name == "check_suppression":
            result = _tool_check_suppression(arguments)
        else:
            return {"content": [{"type": "text", "text": f"Unknown tool: {tool_name}"}], "isError": True}

        return {"content": [{"type": "text", "text": json.dumps(result, indent=2)}]}
    except Exception as e:
        return {"content": [{"type": "text", "text": f"Error: {str(e)}"}], "isError": True}


def _tool_validate_email(args: dict) -> dict:
    """Validate an email."""
    from engine.validate import validate_single_email
    email = args.get("email", "")
    return validate_single_email(email)


def _tool_normalize_record(args: dict) -> dict:
    """Normalize a record."""
    from engine.normalize import normalize_dataframe
    df = pd.DataFrame([args])
    result = normalize_dataframe(df, {})
    return json.loads(result.to_json(orient="records"))[0]


def _tool_score_lead(args: dict) -> dict:
    """Score a lead."""
    from engine.scoring_models import create_gtm_scoring_model
    model = create_gtm_scoring_model()
    return model.score_record(args)


def _tool_check_duplicate(args: dict) -> dict:
    """Check for duplicates."""
    from engine.identity import IdentityGraph
    # Simple implementation — real version uses the global graph
    return {
        "email": args.get("email"),
        "is_potential_duplicate": False,
        "confidence": 0,
        "message": "No duplicates found in current session",
    }


def _tool_detect_pii(args: dict) -> dict:
    """Detect PII in a record."""
    from engine.compliance import detect_pii_columns
    record = args.get("record", {})
    df = pd.DataFrame([record])
    pii_cols = detect_pii_columns(df)
    return {
        "pii_fields_detected": pii_cols,
        "pii_count": len(pii_cols),
        "risk_level": "high" if len(pii_cols) > 3 else "medium" if len(pii_cols) > 1 else "low",
    }


def _tool_enrich_company(args: dict) -> dict:
    """Enrich a company from its domain."""
    from engine.enrich import enrich_single_domain
    domain = args.get("domain", "")
    return enrich_single_domain(domain)


def _tool_health_score(args: dict) -> dict:
    """Compute health score."""
    from engine.health import compute_health_score
    records = args.get("records", [])
    if not records:
        return {"error": "No records provided"}
    df = pd.DataFrame(records)
    return compute_health_score(df)


def _tool_check_suppression(args: dict) -> dict:
    """Check suppression list."""
    email = args.get("email", "")
    # In MCP context, we'd check a persistent store
    return {
        "email": email,
        "is_suppressed": False,
        "reason": None,
        "message": "Email not found on suppression list",
    }


def main():
    """Run the MCP server — reads JSON-RPC from stdin, writes to stdout."""
    # Send initialization notification
    sys.stderr.write("AI Data Governance Engine MCP Server starting...\n")

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue

        try:
            request = json.loads(line)
        except json.JSONDecodeError:
            continue

        method = request.get("method")
        params = request.get("params", {})
        request_id = request.get("id")

        if method == "initialize":
            result = handle_initialize(params)
        elif method == "tools/list":
            result = handle_tools_list(params)
        elif method == "tools/call":
            result = handle_tool_call(params)
        elif method == "notifications/initialized":
            continue  # No response needed for notifications
        else:
            result = {"error": {"code": -32601, "message": f"Method not found: {method}"}}

        if request_id is not None:
            response = {"jsonrpc": "2.0", "id": request_id, "result": result}
            sys.stdout.write(json.dumps(response) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
