"""Full workflow integration test: simulates a user going through the entire platform.

Runs offline (see conftest.py). A step that does not answer 200, or that lacks a key
the UI relies on, is recorded as an issue and fails the test.
"""
import json

from fastapi.testclient import TestClient

from engine.web.app import app


def run_workflow() -> list[str]:
    """Walk the platform the way a user would. Returns the list of issues found."""
    client = TestClient(app, raise_server_exceptions=False)
    issues = []

    def check(label, response, expected_keys=None):
        """Check a response and report issues."""
        if response.status_code != 200:
            issues.append(f"FAIL [{response.status_code}] {label}: {response.text[:200]}")
            return None
        data = response.json()
        if expected_keys:
            for key in expected_keys:
                if key not in data:
                    issues.append(f"MISSING KEY '{key}' in {label}")
        return data

    print("=" * 70)
    print("FULL WORKFLOW INTEGRATION TEST")
    print("=" * 70)

    # ============================================================
    # STEP 1: Load sample data
    # ============================================================
    print("\n--- STEP 1: Load Sample Data ---")
    r = client.post("/api/load-sample")
    data = check("Load sample", r, ["session_id", "records", "fields", "columns", "profile", "preview"])
    session_id = data["session_id"]
    print(f"  Session: {session_id}")
    print(f"  Records: {data['records']}, Fields: {data['fields']}")
    print(f"  Columns: {data['columns']}")

    # ============================================================
    # STEP 2: View data & profile
    # ============================================================
    print("\n--- STEP 2: Data Profiling ---")
    r = client.get(f"/api/{session_id}/data")
    data = check("Get data", r, ["records", "columns"])
    print(f"  Data loaded: {data['records']} records, {data['columns']} columns")

    r = client.get(f"/api/{session_id}/profiling")
    prof = check("Profiling", r)
    if prof:
        print(f"  Profile keys: {list(prof.keys())[:5]}...")

    r = client.get(f"/api/{session_id}/anomalies")
    anom = check("Anomalies", r)
    if anom:
        print(f"  Anomalies found: {len(anom.get('anomalies', []))}")

    r = client.get(f"/api/{session_id}/pii-scan")
    pii = check("PII Scan", r)
    if pii:
        print(f"  PII columns: {pii.get('pii_columns', [])}")

    # ============================================================
    # STEP 3: Data Health Center scan
    # ============================================================
    print("\n--- STEP 3: Data Health Center ---")
    r = client.post(f"/api/{session_id}/health-center/scan")
    health = check("Health scan", r)
    if health and "report" in health:
        report = health["report"]
        print(f"  Overall grade: {report.get('health_grade', 'N/A')}")
        print(f"  Overall score: {report.get('overall_health_score', 'N/A')}")
        print(f"  Total issues: {report.get('total_issues', 0)}")
        dims = report.get("dimension_scores", {})
        for dim_name, dim_score in dims.items():
            print(f"    {dim_name}: {dim_score}/100")

    # ============================================================
    # STEP 4: Normalize data
    # ============================================================
    print("\n--- STEP 4: Normalize ---")
    r = client.post(f"/api/{session_id}/normalize")
    norm = check("Normalize", r)
    if norm:
        print(f"  New columns added: {norm.get('new_columns', [])}")
        print(f"  Records: {norm.get('records', 'N/A')}")

    # ============================================================
    # STEP 5: Validate
    # ============================================================
    print("\n--- STEP 5: Validate ---")
    r = client.post(f"/api/{session_id}/validate")
    val = check("Validate", r)
    if val:
        summary = val.get("validation_summary", {})
        print(f"  Validation summary: {summary}")
        print(f"  Note: {val.get('validation_note', '')}")

    # ============================================================
    # STEP 6: Deduplicate
    # ============================================================
    print("\n--- STEP 6: Deduplicate ---")
    r = client.post(f"/api/{session_id}/deduplicate")
    dedup = check("Deduplicate", r)
    if dedup:
        print(f"  Duplicates found: {dedup.get('duplicates_found', 0)}")
        print(f"  Records remaining: {dedup.get('records_remaining', dedup.get('records_after', 'N/A'))}")

    # ============================================================
    # STEP 7: Enrich
    # ============================================================
    print("\n--- STEP 7: Enrich ---")
    r = client.post(f"/api/{session_id}/enrich")
    enrich = check("Enrich", r)
    if enrich:
        print(f"  Fields added: {enrich.get('fields_added', 0)}")
        print(f"  New columns: {enrich.get('new_columns', [])}")
        print(f"  Records enriched: {enrich.get('records_enriched', 0)}")

    # ============================================================
    # STEP 8: Score (Data Quality)
    # ============================================================
    print("\n--- STEP 8: Data Quality Score ---")
    r = client.post(f"/api/{session_id}/score")
    score = check("Score", r)
    if score:
        print(f"  Score type: {score.get('score_type', 'N/A')}")
        print(f"  Description: {score.get('score_description', '')}")
        print(f"  Tier distribution: {score.get('tier_distribution', {})}")
        print(f"  Dimensions: {score.get('dimensions', {})}")

    # ============================================================
    # STEP 9: Industry Classification
    # ============================================================
    print("\n--- STEP 9: Industry Classification ---")
    r = client.post(f"/api/{session_id}/classify-industry")
    ind = check("Classify industry", r)
    if ind:
        stats = ind.get("stats", {})
        print(f"  Classification stats: {json.dumps(stats, indent=2)[:200]}")

    # ============================================================
    # STEP 10: Buyer Persona Classification
    # ============================================================
    print("\n--- STEP 10: Buyer Persona ---")
    r = client.post(f"/api/{session_id}/buyer-persona/classify")
    bp = check("Buyer persona", r)
    if bp:
        stats = bp.get("stats", {})
        print(f"  Personas: {stats.get('persona_distribution', {})}")
        print(f"  Decision makers: {stats.get('decision_makers', 0)}")

    # ============================================================
    # STEP 11: Title Standardization
    # ============================================================
    print("\n--- STEP 11: Title Standardization ---")
    r = client.post(f"/api/{session_id}/standardize-titles")
    ts = check("Title standardize", r)
    if ts:
        print(f"  Result: {json.dumps(ts, indent=2)[:200]}")

    # ============================================================
    # STEP 12: Phone Intelligence
    # ============================================================
    print("\n--- STEP 12: Phone Intelligence ---")
    r = client.post(f"/api/{session_id}/phone-intel/analyze")
    phone = check("Phone intel", r)
    if phone:
        stats = phone.get("stats", {})
        print(f"  Valid phones: {stats.get('valid_count', 'N/A')}")
        print(f"  Invalid: {stats.get('invalid_count', 'N/A')}")
        print(f"  Line types: {stats.get('line_type_distribution', {})}")

    # ============================================================
    # STEP 13: Bulk Verification
    # ============================================================
    print("\n--- STEP 13: Bulk Verification ---")
    r = client.post(f"/api/{session_id}/bulk-verify")
    bv = check("Bulk verify", r)
    if bv:
        stats = bv.get("stats", {})
        print(f"  Records verified: {stats.get('records_verified', 'N/A')}")
        print(f"  Email results: {stats.get('email_results', {})}")

    # ============================================================
    # STEP 14: AI Quality Rules Auto-Generation
    # ============================================================
    print("\n--- STEP 14: AI Quality Rules ---")
    r = client.post(f"/api/{session_id}/ai-quality/generate")
    aq = check("AI quality rules", r)
    if aq and "result" in aq:
        result = aq["result"]
        print(f"  Rules generated: {result.get('rules_generated', 0)}")
        print(f"  Columns analyzed: {result.get('columns_analyzed', 0)}")

    r = client.post(f"/api/{session_id}/ai-quality/anomalies")
    anomalies = check("AI anomalies", r)
    if anomalies and "result" in anomalies:
        result = anomalies["result"]
        print(f"  Anomalies: {result.get('total_anomalies', 0)}")
        print(f"  Severity: {result.get('severity_distribution', {})}")

    # ============================================================
    # STEP 15: Segment
    # ============================================================
    print("\n--- STEP 15: Segment ---")
    r = client.post(f"/api/{session_id}/segment", json={"rules": [{"field": "country", "operator": "==", "value": "United States"}]})
    seg = check("Segment", r)
    if seg:
        print(f"  Segment size: {seg.get('segment_size', 'N/A')}/{seg.get('total_records', 'N/A')}")
        print(f"  Segment rate: {seg.get('segment_rate', 0)*100:.1f}%")

    # ============================================================
    # STEP 16: Export formats
    # ============================================================
    print("\n--- STEP 16: Export ---")
    r = client.get(f"/api/{session_id}/export")
    exp = check("Export CSV", r)
    if exp:
        print(f"  Export available: {bool(exp)}")

    r = client.post(f"/api/{session_id}/export-format", json={"format": "json"})
    check("Export JSON", r)

    r = client.post(f"/api/{session_id}/export-format", json={"format": "hubspot"})
    check("Export HubSpot", r)

    r = client.post(f"/api/{session_id}/export-format", json={"format": "salesforce"})
    check("Export Salesforce", r)

    # ============================================================
    # STEP 17: Governance Report
    # ============================================================
    print("\n--- STEP 17: Governance Report ---")
    r = client.get(f"/api/{session_id}/governance-report")
    gov = check("Governance report", r)
    if gov:
        print(f"  Report keys: {list(gov.keys())}")

    # ============================================================
    # STEP 18: Audit Log
    # ============================================================
    print("\n--- STEP 18: Audit Log ---")
    r = client.get(f"/api/{session_id}/audit-log")
    audit = check("Audit log", r)
    if audit:
        entries = audit.get("entries", audit.get("log", []))
        print(f"  Audit entries: {len(entries)}")

    # ============================================================
    # STEP 19: Undo/Redo/History
    # ============================================================
    print("\n--- STEP 19: Undo/Redo ---")
    r = client.get(f"/api/{session_id}/history")
    hist = check("History", r)
    if hist:
        versions = hist.get("versions", hist.get("history", []))
        print(f"  History versions: {len(versions)}")

    r = client.post(f"/api/{session_id}/undo")
    check("Undo", r)

    r = client.post(f"/api/{session_id}/redo")
    check("Redo", r)

    # ============================================================
    # STEP 20: Form Intelligence
    # ============================================================
    print("\n--- STEP 20: Form Intelligence ---")
    r = client.post("/api/forms/verify", json={"data": {"email": "vp@enterprise.com", "first_name": "John", "last_name": "Smith", "company": "Acme", "phone": "+14155551234"}})
    form = check("Form verify", r)
    if form:
        print(f"  Valid: {form.get('is_valid', 'N/A')}")
        print(f"  Issues: {form.get('issues', [])}")

    r = client.post("/api/forms/score-lead", json={"submission": {"email": "vp@enterprise.com", "job_title": "VP of Engineering", "employees": 500, "company": "BigCo"}})
    lead = check("Form lead score", r)
    if lead:
        print(f"  Lead score: {lead.get('score', 'N/A')}, Tier: {lead.get('tier', 'N/A')}")
        print(f"  Factors: {lead.get('factors', [])}")

    # ============================================================
    # STEP 21: CSV Enrichment Pipeline
    # ============================================================
    print("\n--- STEP 21: CSV Enrichment Pipeline ---")
    r = client.post(f"/api/{session_id}/csv-enrichment/pipeline", json={"steps": ["normalize", "country"]})
    csv_pipe = check("CSV enrichment pipeline", r)
    if csv_pipe:
        stats = csv_pipe.get("stats", {})
        print(f"  Records processed: {stats.get('records_processed', 'N/A')}")
        print(f"  Columns added: {stats.get('columns_added', 'N/A')}")

    # ============================================================
    # STEP 22: Final data check
    # ============================================================
    print("\n--- STEP 22: Final Data Check ---")
    r = client.get(f"/api/{session_id}/data")
    final = check("Final data", r)
    if final:
        print(f"  Final records: {final['records']}")
        print(f"  Final columns: {final['columns']}")
        # Show columns
        preview = final.get("preview", [])
        if preview:
            print(f"  All columns: {list(preview[0].keys())}")

    # ============================================================
    # STEP 23: Check various standalone features
    # ============================================================
    print("\n--- STEP 23: Standalone Feature Checks ---")

    # Bounce prediction (session-based)
    r = client.post(f"/api/{session_id}/bounce-prediction")
    bp_result = check("Bounce predict (session)", r)
    if bp_result:
        print(f"  Bounce prediction result keys: {list(bp_result.keys())}")

    # Catch-all detection (session-based)
    r = client.post(f"/api/{session_id}/catch-all-detection")
    ca = check("Catch-all (session)", r)
    if ca:
        print(f"  Catch-all result keys: {list(ca.keys())}")

    # Single-record bounce prediction
    r = client.post("/api/bounce-predict", json={"email": "test@mailinator.com"})
    bp_single = check("Bounce predict (single)", r)
    if bp_single:
        print(f"  Email: {bp_single.get('email')}, Probability: {bp_single.get('bounce_probability')}")
        print(f"  Risk: {bp_single.get('bounce_risk_level')}, Factors: {bp_single.get('bounce_factors', [])}")

    # Single-record catch-all detection
    r = client.post("/api/catch-all-detect", json={"domain": "smallcompany.io"})
    ca_single = check("Catch-all detect (single)", r)
    if ca_single:
        print(f"  Domain: {ca_single.get('domain')}, Prediction: {ca_single.get('prediction')}")
        print(f"  Confidence: {ca_single.get('confidence')}, Is catch-all: {ca_single.get('is_catch_all')}")

    # Single phone intelligence
    r = client.post("/api/phone-intel/analyze", json={"phone": "+44 7911 123456"})
    pi = check("Phone intel single", r)
    if pi:
        print(f"  Country: {pi.get('country', 'N/A')}, Line: {pi.get('line_type', 'N/A')}")

    # AI ICP
    r = client.post("/api/ai-icp/define", json={"description": "Mid-market SaaS companies with 100-1000 employees, Series B+, using a CRM and a marketing automation tool, headquartered in North America"})
    icp = check("AI ICP define", r)
    if icp:
        print(f"  ICP parsed criteria: {json.dumps(icp.get('parsed_criteria', {}), indent=2)[:300]}")

    # Next best action
    r = client.post("/api/next-best-action/recommend", json={"score": 85, "stage": "mql", "signals": ["pricing_page_visit", "demo_request"], "name": "Asha Verma"})
    nba = check("Next best action", r)
    if nba:
        print(f"  Recommendations: {len(nba.get('recommendations', []))}")
        for rec in nba.get("recommendations", [])[:3]:
            print(f"    - {rec.get('action', 'N/A')} (priority: {rec.get('priority', 'N/A')})")

    return issues


def test_full_workflow_has_no_issues():
    issues = run_workflow()
    assert not issues, f"{len(issues)} issues: {issues}"


if __name__ == "__main__":
    found = run_workflow()
    print("ALL STEPS COMPLETED SUCCESSFULLY!" if not found else f"{len(found)} ISSUES FOUND: {found}")
