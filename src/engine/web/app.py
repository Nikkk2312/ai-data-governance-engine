"""FastAPI web application — the interactive platform UI."""

from __future__ import annotations

import json
import tempfile
import uuid
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, File, UploadFile, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from engine.ingest import load_file, profile_dataset
from engine.normalize import normalize_dataframe
from engine.dedupe import deduplicate
from engine.scoring import score_dataset
from engine.validate import validate_dataframe
from engine.enrich import enrich_dataframe
from engine.llm import classify_titles_batch
from engine.monitor import detect_stale_records, generate_decay_report
from engine.audit import AuditLog

app = FastAPI(title="AI-Data Governance Engine", version="0.1.0")

# In-memory session store (for demo — production would use Redis/DB)
sessions: dict[str, dict] = {}

WEB_DIR = Path(__file__).parent


@app.get("/", response_class=HTMLResponse)
async def index():
    """Serve the main platform UI."""
    html_path = WEB_DIR / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.post("/api/load-sample")
async def load_sample():
    """Load the built-in sample dataset (200 records)."""
    session_id = str(uuid.uuid4())[:8]
    sample_path = Path(__file__).parent.parent.parent.parent / "data" / "sample_leads.csv"

    if not sample_path.exists():
        return JSONResponse({"error": "Sample file not found"}, status_code=404)

    df = load_file(sample_path)
    profile = profile_dataset(df)

    sessions[session_id] = {
        "df_original": df.copy(),
        "df_current": df.copy(),
        "profile": profile,
        "audit": AuditLog(),
        "stages_completed": [],
        "stats": {},
    }

    return JSONResponse({
        "session_id": session_id,
        "filename": "sample_leads.csv (200 records)",
        "records": len(df),
        "fields": len(df.columns),
        "columns": list(df.columns),
        "profile": profile,
        "preview": json.loads(df.head(15).to_json(orient="records")),
    })


@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)):
    """Upload a data file and return initial profile."""
    session_id = str(uuid.uuid4())[:8]

    # Save uploaded file to temp
    suffix = Path(file.filename).suffix
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    content = await file.read()
    tmp.write(content)
    tmp.close()

    # Load and profile
    df = load_file(tmp.name)
    profile = profile_dataset(df)

    # Store in session
    sessions[session_id] = {
        "df_original": df.copy(),
        "df_current": df.copy(),
        "profile": profile,
        "audit": AuditLog(),
        "stages_completed": [],
        "stats": {},
    }

    return JSONResponse({
        "session_id": session_id,
        "filename": file.filename,
        "records": len(df),
        "fields": len(df.columns),
        "columns": list(df.columns),
        "profile": profile,
        "preview": json.loads(df.head(10).to_json(orient="records")),
    })


@app.post("/api/{session_id}/normalize")
async def run_normalize(session_id: str):
    """Run normalization stage."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    session = sessions[session_id]
    df = session["df_current"].copy()
    config = _get_config()

    df = normalize_dataframe(df, config)
    session["df_current"] = df
    session["stages_completed"].append("normalize")

    # Compute changes
    new_cols = [c for c in df.columns if c not in session["df_original"].columns]

    return JSONResponse({
        "status": "ok",
        "new_columns": new_cols,
        "records": len(df),
        "preview": json.loads(df.head(10).to_json(orient="records", default_handler=str)),
    })


@app.post("/api/{session_id}/deduplicate")
async def run_deduplicate(session_id: str):
    """Run deduplication stage."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    session = sessions[session_id]
    df = session["df_current"].copy()
    config = _get_config()

    df, stats = deduplicate(df, config)
    session["df_current"] = df
    session["stages_completed"].append("deduplicate")
    session["stats"]["dedup"] = stats

    return JSONResponse({
        "status": "ok",
        "stats": stats,
        "records_after": len(df),
        "preview": json.loads(df.head(10).to_json(orient="records", default_handler=str)),
    })


@app.post("/api/{session_id}/validate")
async def run_validate(session_id: str):
    """Run email validation stage."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    session = sessions[session_id]
    df = session["df_current"].copy()
    audit = session["audit"]

    df = validate_dataframe(df, audit, skip_smtp=True)
    session["df_current"] = df
    session["stages_completed"].append("validate")

    # Validation summary
    val_summary = {}
    if "email_category" in df.columns:
        val_summary = df["email_category"].value_counts().to_dict()

    return JSONResponse({
        "status": "ok",
        "validation_summary": val_summary,
        "records": len(df),
        "preview": json.loads(df.head(10).to_json(orient="records", default_handler=str)),
    })


@app.post("/api/{session_id}/enrich")
async def run_enrich(session_id: str):
    """Run enrichment stage."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    session = sessions[session_id]
    df = session["df_current"].copy()
    audit = session["audit"]

    df = enrich_dataframe(df, audit, max_records=20)
    session["df_current"] = df
    session["stages_completed"].append("enrich")

    enriched_count = sum(1 for e in audit.entries if e["change_type"] == "enrich")

    return JSONResponse({
        "status": "ok",
        "fields_enriched": enriched_count,
        "records": len(df),
        "preview": json.loads(df.head(10).to_json(orient="records", default_handler=str)),
    })


@app.post("/api/{session_id}/classify")
async def run_classify(session_id: str):
    """Run title classification stage."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    session = sessions[session_id]
    df = session["df_current"].copy()

    df = classify_titles_batch(df)
    session["df_current"] = df
    session["stages_completed"].append("classify")

    classified = int(df["seniority"].notna().sum()) if "seniority" in df.columns else 0

    return JSONResponse({
        "status": "ok",
        "titles_classified": classified,
        "records": len(df),
        "preview": json.loads(df.head(10).to_json(orient="records", default_handler=str)),
    })


@app.post("/api/{session_id}/score")
async def run_score(session_id: str):
    """Run AI-readiness scoring stage."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    session = sessions[session_id]
    df = session["df_current"].copy()
    config = _get_config()

    df = score_dataset(df, config)
    session["df_current"] = df
    session["stages_completed"].append("score")

    # Score summary
    tier_dist = df["tier"].value_counts().to_dict() if "tier" in df.columns else {}
    dimensions = {}
    for dim in ["completeness", "consistency", "connectedness", "currentness", "composite"]:
        if dim in df.columns:
            dimensions[dim] = round(float(df[dim].mean()), 4)

    return JSONResponse({
        "status": "ok",
        "tier_distribution": tier_dist,
        "dimensions": dimensions,
        "records": len(df),
        "preview": json.loads(df.head(10).to_json(orient="records", default_handler=str)),
    })


@app.post("/api/{session_id}/monitor")
async def run_monitor(session_id: str):
    """Run freshness monitoring stage."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    session = sessions[session_id]
    df = session["df_current"].copy()

    df = detect_stale_records(df)
    decay_report = generate_decay_report(df)
    session["df_current"] = df
    session["stages_completed"].append("monitor")

    return JSONResponse({
        "status": "ok",
        "decay_report": decay_report,
        "records": len(df),
        "preview": json.loads(df.head(10).to_json(orient="records", default_handler=str)),
    })


@app.get("/api/{session_id}/data")
async def get_data(session_id: str):
    """Get current state of the dataset."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    session = sessions[session_id]
    df = session["df_current"]

    return JSONResponse({
        "records": len(df),
        "columns": list(df.columns),
        "stages_completed": session["stages_completed"],
        "audit_count": len(session["audit"].entries),
        "data": json.loads(df.to_json(orient="records", default_handler=str)),
    })


@app.get("/api/{session_id}/audit")
async def get_audit(session_id: str):
    """Get audit log."""
    if session_id not in sessions:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    session = sessions[session_id]
    return JSONResponse({
        "summary": session["audit"].summary,
        "entries": session["audit"].entries[-50:],  # Last 50
    })


def _get_config() -> dict:
    """Load default config."""
    import yaml
    config_path = Path(__file__).parent.parent.parent.parent / "config" / "default.yaml"
    if config_path.exists():
        return yaml.safe_load(config_path.read_text(encoding="utf-8"))
    return {}


def start():
    """Entry point to start the web server."""
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)


if __name__ == "__main__":
    start()
