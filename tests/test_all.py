"""Comprehensive endpoint test: call every endpoint the way a user of the API would.

Runs offline (see conftest.py). Every call must answer 200.
"""
import json

from fastapi.testclient import TestClient

from engine.web.app import app


def call_every_endpoint() -> list[tuple[str, int]]:
    """Call each endpoint once with a plausible request. Returns (label, status code) pairs."""
    client = TestClient(app, raise_server_exceptions=False)
    results = []

    # Load sample first
    r = client.post("/api/load-sample")
    results.append(("POST /api/load-sample", r.status_code))
    session_id = r.json().get("session_id", "")

    # Core endpoints
    r = client.get("/api/health"); results.append(("GET health", r.status_code))
    r = client.get("/api/sessions"); results.append(("GET sessions", r.status_code))
    r = client.get(f"/api/{session_id}/data"); results.append(("GET data", r.status_code))
    r = client.post(f"/api/{session_id}/validate"); results.append(("POST validate", r.status_code))
    r = client.post(f"/api/{session_id}/normalize"); results.append(("POST normalize", r.status_code))
    r = client.post(f"/api/{session_id}/deduplicate"); results.append(("POST deduplicate", r.status_code))
    r = client.post(f"/api/{session_id}/score"); results.append(("POST score", r.status_code))
    r = client.post(f"/api/{session_id}/enrich"); results.append(("POST enrich", r.status_code))
    r = client.post(f"/api/{session_id}/suppress", json={"rules": [{"field": "email", "condition": "contains", "value": "competitor.com"}]}); results.append(("POST suppress", r.status_code))
    r = client.get(f"/api/{session_id}/export"); results.append(("GET export", r.status_code))
    r = client.get(f"/api/{session_id}/governance-report"); results.append(("GET governance-report", r.status_code))
    r = client.post(f"/api/{session_id}/column-mapping", json={"mappings": {"email": "email_address"}}); results.append(("POST column-mapping", r.status_code))
    # rename it back, so the calls below still find the email column
    r = client.post(f"/api/{session_id}/column-mapping", json={"mappings": {"email_address": "email"}}); results.append(("POST column-mapping back", r.status_code))
    r = client.post(f"/api/{session_id}/segment", json={"rules": [{"field": "icp_score", "operator": ">=", "value": 50}]}); results.append(("POST segment", r.status_code))
    r = client.get(f"/api/{session_id}/audit-log"); results.append(("GET audit-log", r.status_code))
    r = client.get(f"/api/{session_id}/stats"); results.append(("GET stats", r.status_code))
    r = client.get(f"/api/{session_id}/pii-scan"); results.append(("GET pii-scan", r.status_code))
    r = client.get(f"/api/{session_id}/health-score"); results.append(("GET health-score", r.status_code))
    r = client.get(f"/api/{session_id}/field-stats"); results.append(("GET field-stats", r.status_code))
    r = client.post(f"/api/{session_id}/custom-rules", json={"rules": [{"field": "email", "rule": "not_empty"}]}); results.append(("POST custom-rules", r.status_code))
    r = client.post("/api/compare", json={"session_ids": [session_id, session_id]}); results.append(("POST compare", r.status_code))
    r = client.get(f"/api/{session_id}/profiling"); results.append(("GET profiling", r.status_code))
    r = client.get(f"/api/{session_id}/anomalies"); results.append(("GET anomalies", r.status_code))
    r = client.post(f"/api/{session_id}/undo"); results.append(("POST undo", r.status_code))
    r = client.post(f"/api/{session_id}/redo"); results.append(("POST redo", r.status_code))
    r = client.get(f"/api/{session_id}/history"); results.append(("GET history", r.status_code))
    r = client.get(f"/api/{session_id}/contract/generate"); results.append(("GET contract/generate", r.status_code))
    r = client.post(f"/api/{session_id}/contract/validate", json={}); results.append(("POST contract/validate", r.status_code))
    r = client.post(f"/api/{session_id}/identity"); results.append(("POST identity", r.status_code))
    r = client.get("/api/identity/stats"); results.append(("GET identity/stats", r.status_code))
    r = client.post(f"/api/{session_id}/scoring-model", json={"model": "gtm"}); results.append(("POST scoring-model", r.status_code))
    r = client.get("/api/cache/stats"); results.append(("GET cache/stats", r.status_code))
    r = client.get(f"/api/{session_id}/lineage"); results.append(("GET lineage", r.status_code))
    r = client.post(f"/api/{session_id}/query", json={"query": "how many records"}); results.append(("POST query", r.status_code))
    r = client.post(f"/api/{session_id}/waterfall"); results.append(("POST waterfall", r.status_code))
    r = client.post(f"/api/{session_id}/lookalike", json={}); results.append(("POST lookalike", r.status_code))
    r = client.post("/api/scheduler/create", json={"name": "test", "operations": ["validate"], "interval": "daily"}); results.append(("POST scheduler/create", r.status_code))
    r = client.get("/api/scheduler/list"); results.append(("GET scheduler/list", r.status_code))
    r = client.post("/api/auth/keys/create", json={"name": "test-key"}); results.append(("POST auth/keys/create", r.status_code))

    # NEW batch 2 endpoints
    r = client.post(f"/api/{session_id}/retention/evaluate"); results.append(("POST retention/evaluate", r.status_code))
    r = client.post(f"/api/{session_id}/retention/enforce"); results.append(("POST retention/enforce", r.status_code))
    r = client.post("/api/retention/policies", json={"action": "list"}); results.append(("POST retention/policies", r.status_code))
    r = client.post(f"/api/{session_id}/lookup/apply", json={"table": "country", "column": "country"}); results.append(("POST lookup/apply", r.status_code))
    r = client.get("/api/lookup/tables"); results.append(("GET lookup/tables", r.status_code))
    r = client.get(f"/api/{session_id}/drift"); results.append(("GET drift", r.status_code))
    r = client.post(f"/api/{session_id}/drift/snapshot", json={"label": "test"}); results.append(("POST drift/snapshot", r.status_code))
    r = client.post(f"/api/{session_id}/bulk/update", json={"field": "country", "value": "US"}); results.append(("POST bulk/update", r.status_code))
    r = client.post(f"/api/{session_id}/bulk/clear", json={"fields": ["state"]}); results.append(("POST bulk/clear", r.status_code))
    r = client.post(f"/api/{session_id}/bulk/transform", json={"field": "email", "operation": "lowercase"}); results.append(("POST bulk/transform", r.status_code))
    r = client.post(f"/api/{session_id}/routing", json={"round_robin": ["rep_a", "rep_b", "rep_c"]}); results.append(("POST routing", r.status_code))
    r = client.post(f"/api/{session_id}/computed-columns", json={"type": "completeness", "name": "row_fill"}); results.append(("POST computed-columns", r.status_code))
    r = client.post(f"/api/{session_id}/signals", json={}); results.append(("POST signals", r.status_code))
    r = client.get("/api/signals/list"); results.append(("GET signals/list", r.status_code))

    # NEW batch 3 endpoints
    r = client.post(f"/api/{session_id}/export-format", json={"format": "summary"}); results.append(("POST export-format", r.status_code))
    r = client.post(f"/api/{session_id}/sandbox/create"); results.append(("POST sandbox/create", r.status_code))
    r = client.get("/api/sandbox/list"); results.append(("GET sandbox/list", r.status_code))
    r = client.get(f"/api/{session_id}/dedup-stats"); results.append(("GET dedup-stats", r.status_code))
    r = client.post(f"/api/{session_id}/territory/assign", json={"territories": [{"name": "West", "owner": "rep_a", "criteria": {"country": ["US", "CA"]}}]}); results.append(("POST territory/assign", r.status_code))
    r = client.post(f"/api/{session_id}/territory/transfer", json={"from": "rep_a", "to": "rep_b"}); results.append(("POST territory/transfer", r.status_code))
    r = client.get("/api/territory/list"); results.append(("GET territory/list", r.status_code))
    r = client.post("/api/webhooks/register", json={"name": "test_hook", "url": "https://example.com/webhook", "events": ["*"]}); results.append(("POST webhooks/register", r.status_code))
    r = client.get("/api/webhooks/list"); results.append(("GET webhooks/list", r.status_code))
    r = client.post("/api/webhooks/test", json={"event": "test.ping", "payload": {"msg": "hello"}}); results.append(("POST webhooks/test", r.status_code))
    r = client.get("/api/webhooks/events"); results.append(("GET webhooks/events", r.status_code))

    # NEW batch 4 endpoints
    r = client.post("/api/dsar/create", json={"email": "test@example.com", "type": "access"}); results.append(("POST dsar/create", r.status_code))
    dsar_id = r.json().get("request", {}).get("id", "")
    r = client.post(f"/api/dsar/{dsar_id}/process", json={"session_id": session_id}); results.append(("POST dsar/process", r.status_code))
    r = client.get("/api/dsar/list"); results.append(("GET dsar/list", r.status_code))
    r = client.post(f"/api/{session_id}/job-changes", json={"action": "baseline"}); results.append(("POST job-changes baseline", r.status_code))
    r = client.post(f"/api/{session_id}/job-changes", json={"action": "detect"}); results.append(("POST job-changes detect", r.status_code))
    r = client.get("/api/rbac/roles"); results.append(("GET rbac/roles", r.status_code))
    r = client.post("/api/rbac/users", json={"action": "create", "user_id": "u1", "name": "Test User", "email": "test@co.com", "roles": ["analyst"]}); results.append(("POST rbac/users create", r.status_code))
    r = client.post("/api/rbac/users", json={"action": "check_permission", "user_id": "u1", "permission": "read"}); results.append(("POST rbac check_permission", r.status_code))

    # NEW batch 5 endpoints
    r = client.get(f"/api/{session_id}/review-queue"); results.append(("GET review-queue", r.status_code))
    r = client.post("/api/review-queue/decide", json={"id": "test", "decision": "skipped"}); results.append(("POST review-queue/decide", r.status_code))
    r = client.get(f"/api/{session_id}/recommendations"); results.append(("GET recommendations", r.status_code))
    r = client.get(f"/api/{session_id}/score-explanations"); results.append(("GET score-explanations", r.status_code))
    r = client.get(f"/api/{session_id}/deliverability"); results.append(("GET deliverability", r.status_code))

    # NEW batch 6 endpoints: Import Cleanse, TLD Country, Consent, Predictive, Documentation, Tombstone
    r = client.post(f"/api/{session_id}/import-cleanse"); results.append(("POST import-cleanse", r.status_code))
    r = client.get(f"/api/{session_id}/import-cleanse"); results.append(("GET import-cleanse", r.status_code))
    r = client.post(f"/api/{session_id}/tld-country"); results.append(("POST tld-country", r.status_code))
    r = client.get(f"/api/{session_id}/tld-country"); results.append(("GET tld-country", r.status_code))
    r = client.post("/api/consent/record", json={"email": "test@example.com", "channel": "email", "status": "opted_in"}); results.append(("POST consent/record", r.status_code))
    r = client.post("/api/consent/bulk-opt-in", json={"emails": ["a@test.com", "b@test.com"]}); results.append(("POST consent/bulk-opt-in", r.status_code))
    r = client.post("/api/consent/bulk-opt-out", json={"emails": ["c@test.com"]}); results.append(("POST consent/bulk-opt-out", r.status_code))
    r = client.get("/api/consent/check/test@example.com"); results.append(("GET consent/check", r.status_code))
    r = client.get("/api/consent/contact/test@example.com"); results.append(("GET consent/contact", r.status_code))
    r = client.get("/api/consent/stats"); results.append(("GET consent/stats", r.status_code))
    r = client.post(f"/api/{session_id}/consent/apply"); results.append(("POST consent/apply", r.status_code))
    r = client.post(f"/api/{session_id}/consent/filter", json={"channel": "email"}); results.append(("POST consent/filter", r.status_code))
    r = client.post(f"/api/{session_id}/predictive-score", json={}); results.append(("POST predictive-score", r.status_code))
    r = client.get(f"/api/{session_id}/predictive-score"); results.append(("GET predictive-score", r.status_code))
    r = client.get("/api/predictive-score/model"); results.append(("GET predictive-score/model", r.status_code))
    r = client.get(f"/api/{session_id}/documentation"); results.append(("GET documentation", r.status_code))
    r = client.get(f"/api/{session_id}/data-dictionary"); results.append(("GET data-dictionary", r.status_code))
    r = client.get("/api/tombstones"); results.append(("GET tombstones", r.status_code))
    r = client.get("/api/tombstones/search"); results.append(("GET tombstones/search", r.status_code))
    r = client.get("/api/tombstones/stats"); results.append(("GET tombstones/stats", r.status_code))
    r = client.post("/api/tombstones/purge", json={"max_age_days": 365}); results.append(("POST tombstones/purge", r.status_code))
    r = client.post(f"/api/{session_id}/tombstone-archive", json={"indices": [0], "reason": "test_archive"}); results.append(("POST tombstone-archive", r.status_code))
    r = client.get("/api/tombstones/search?email=test"); results.append(("GET tombstones/search?email", r.status_code))

    # NEW batch 7 endpoints: Duplicate Prevention, Association, Templates, Spam Traps, Buying Stage, Multi-Object, Field History
    r = client.post(f"/api/{session_id}/duplicate-check", json={"email": "test@example.com", "full_name": "John Doe"}); results.append(("POST duplicate-check", r.status_code))
    r = client.post(f"/api/{session_id}/duplicate-check-batch", json={"records": [{"email": "a@b.com"}, {"email": "c@d.com"}]}); results.append(("POST duplicate-check-batch", r.status_code))
    r = client.get("/api/duplicate-blocker/stats"); results.append(("GET duplicate-blocker/stats", r.status_code))
    r = client.post(f"/api/{session_id}/associate"); results.append(("POST associate", r.status_code))
    r = client.get("/api/associations/stats"); results.append(("GET associations/stats", r.status_code))
    r = client.get("/api/templates/list"); results.append(("GET templates/list", r.status_code))
    r = client.post("/api/templates/create", json={"name": "test_tmpl", "rules": [{"name": "trim", "field_pattern": ".*", "operation": "trim"}]}); results.append(("POST templates/create", r.status_code))
    r = client.post(f"/api/{session_id}/templates/apply", json={"template_name": "email_cleanup"}); results.append(("POST templates/apply", r.status_code))
    r = client.post(f"/api/{session_id}/spam-traps"); results.append(("POST spam-traps", r.status_code))
    r = client.get(f"/api/{session_id}/spam-traps"); results.append(("GET spam-traps", r.status_code))
    r = client.post(f"/api/{session_id}/spam-traps/filter", json={"remove_risk": "high"}); results.append(("POST spam-traps/filter", r.status_code))
    r = client.post(f"/api/{session_id}/buying-stage"); results.append(("POST buying-stage", r.status_code))
    r = client.get(f"/api/{session_id}/buying-stage"); results.append(("GET buying-stage", r.status_code))
    r = client.post(f"/api/{session_id}/multi-object/cross-dedup", json={"match_field": "email"}); results.append(("POST multi-object/cross-dedup", r.status_code))
    r = client.get(f"/api/{session_id}/field-history"); results.append(("GET field-history", r.status_code))
    r = client.get("/api/field-history/stats"); results.append(("GET field-history/stats", r.status_code))

    # NEW batch 8: Probabilistic Match, Propensity, Prompts, Account Scoring, Lifecycle
    r = client.post(f"/api/{session_id}/probabilistic-match", json={"threshold": 0.8}); results.append(("POST probabilistic-match", r.status_code))
    r = client.post(f"/api/{session_id}/probabilistic-match/check", json={"email": "test@example.com", "full_name": "John Doe"}); results.append(("POST probabilistic-match/check", r.status_code))
    r = client.post(f"/api/{session_id}/propensity", json={}); results.append(("POST propensity", r.status_code))
    r = client.get(f"/api/{session_id}/propensity"); results.append(("GET propensity", r.status_code))
    r = client.get("/api/prompts/list"); results.append(("GET prompts/list", r.status_code))
    r = client.get("/api/prompts/stats"); results.append(("GET prompts/stats", r.status_code))
    r = client.post("/api/prompts/render", json={"name": "title_classification", "context": {"title": "VP Sales"}}); results.append(("POST prompts/render", r.status_code))
    r = client.post("/api/prompts/create", json={"name": "test_prompt", "template": "Hello {name}", "category": "test"}); results.append(("POST prompts/create", r.status_code))
    r = client.post(f"/api/{session_id}/account-score"); results.append(("POST account-score", r.status_code))
    r = client.get(f"/api/{session_id}/account-score"); results.append(("GET account-score", r.status_code))
    r = client.post(f"/api/{session_id}/lifecycle"); results.append(("POST lifecycle", r.status_code))
    r = client.get(f"/api/{session_id}/lifecycle"); results.append(("GET lifecycle", r.status_code))
    r = client.post(f"/api/{session_id}/lifecycle/advance"); results.append(("POST lifecycle/advance", r.status_code))

    # NEW batch 9: Workflows, Jurisdiction, Dynamic Scoring
    r = client.post(f"/api/{session_id}/workflows/run"); results.append(("POST workflows/run", r.status_code))
    r = client.post("/api/workflows/create", json={"name": "test_wf", "triggers": [{"type": "field_not_empty", "field": "email"}], "actions": [{"type": "tag", "params": {"tag": "tested"}}]}); results.append(("POST workflows/create", r.status_code))
    r = client.get("/api/workflows/list"); results.append(("GET workflows/list", r.status_code))
    r = client.get("/api/workflows/stats"); results.append(("GET workflows/stats", r.status_code))
    r = client.post(f"/api/{session_id}/jurisdiction"); results.append(("POST jurisdiction", r.status_code))
    r = client.get(f"/api/{session_id}/jurisdiction"); results.append(("GET jurisdiction", r.status_code))
    r = client.get("/api/jurisdictions/list"); results.append(("GET jurisdictions/list", r.status_code))
    r = client.post(f"/api/{session_id}/jurisdiction/check", json={"jurisdiction": "GDPR"}); results.append(("POST jurisdiction/check", r.status_code))
    r = client.post(f"/api/{session_id}/dynamic-score", json={"profile": "data_quality"}); results.append(("POST dynamic-score", r.status_code))
    r = client.get(f"/api/{session_id}/dynamic-score"); results.append(("GET dynamic-score", r.status_code))
    r = client.get("/api/scoring-profiles/list"); results.append(("GET scoring-profiles/list", r.status_code))
    r = client.post("/api/scoring-profiles/create", json={"name": "test_profile", "criteria": [{"field": "email", "weight": 1.0, "scoring_type": "completeness"}]}); results.append(("POST scoring-profiles/create", r.status_code))

    # NEW batch 10: LSH, Match Config, Speed-to-Lead
    r = client.post(f"/api/{session_id}/lsh/index"); results.append(("POST lsh/index", r.status_code))
    r = client.post(f"/api/{session_id}/lsh/candidates"); results.append(("POST lsh/candidates", r.status_code))
    r = client.post(f"/api/{session_id}/lsh/search", json={"query": "john doe acme"}); results.append(("POST lsh/search", r.status_code))
    r = client.get("/api/lsh/stats"); results.append(("GET lsh/stats", r.status_code))
    r = client.post(f"/api/{session_id}/match-config/run", json={"profile": "standard"}); results.append(("POST match-config/run", r.status_code))
    r = client.get("/api/match-config/profiles"); results.append(("GET match-config/profiles", r.status_code))
    r = client.post("/api/match-config/create", json={"name": "test_match", "fields": [{"field": "email", "match_type": "exact", "threshold": 100}]}); results.append(("POST match-config/create", r.status_code))
    r = client.post(f"/api/{session_id}/speed-to-lead", json={"reps": ["alice", "bob"]}); results.append(("POST speed-to-lead", r.status_code))
    r = client.get(f"/api/{session_id}/speed-to-lead"); results.append(("GET speed-to-lead", r.status_code))
    r = client.get("/api/speed-to-lead/queue"); results.append(("GET speed-to-lead/queue", r.status_code))
    r = client.get("/api/speed-to-lead/sla"); results.append(("GET speed-to-lead/sla", r.status_code))

    # NEW batch 11: Golden Record, Duplicate Alerts, Audiences, Negative Scoring, Sync Health, Inactive Detection
    r = client.post(f"/api/{session_id}/golden-record/preview", json={"indices": [0, 1]}); results.append(("POST golden-record/preview", r.status_code))
    r = client.post(f"/api/{session_id}/golden-record/merge", json={"pairs": [[0, 1]]}); results.append(("POST golden-record/merge", r.status_code))
    r = client.get("/api/golden-record/stats"); results.append(("GET golden-record/stats", r.status_code))
    r = client.post(f"/api/{session_id}/duplicate-alerts/scan"); results.append(("POST duplicate-alerts/scan", r.status_code))
    r = client.get("/api/duplicate-alerts/list"); results.append(("GET duplicate-alerts/list", r.status_code))
    r = client.get("/api/duplicate-alerts/trend"); results.append(("GET duplicate-alerts/trend", r.status_code))
    r = client.post(f"/api/{session_id}/audiences/evaluate"); results.append(("POST audiences/evaluate", r.status_code))
    r = client.post("/api/audiences/create", json={"name": "test_aud", "criteria": [{"field": "email", "operator": "not_empty", "value": True}]}); results.append(("POST audiences/create", r.status_code))
    r = client.get("/api/audiences/list"); results.append(("GET audiences/list", r.status_code))
    r = client.post(f"/api/{session_id}/negative-scoring"); results.append(("POST negative-scoring", r.status_code))
    r = client.get(f"/api/{session_id}/negative-scoring"); results.append(("GET negative-scoring", r.status_code))
    r = client.get("/api/negative-scoring/signals"); results.append(("GET negative-scoring/signals", r.status_code))
    r = client.get("/api/sync-health/dashboard"); results.append(("GET sync-health/dashboard", r.status_code))
    r = client.post("/api/sync-health/record", json={"source": "csv", "direction": "inbound", "records": 100}); results.append(("POST sync-health/record", r.status_code))
    r = client.get("/api/sync-health/freshness"); results.append(("GET sync-health/freshness", r.status_code))
    r = client.post(f"/api/{session_id}/inactive-emails"); results.append(("POST inactive-emails", r.status_code))
    r = client.get(f"/api/{session_id}/inactive-emails"); results.append(("GET inactive-emails", r.status_code))
    r = client.post(f"/api/{session_id}/inactive-emails/filter", json={"remove_risk": "high"}); results.append(("POST inactive-emails/filter", r.status_code))

    # --- New Batch: Enrichment Credits ---
    r = client.post("/api/enrichment-credits/record", json={"provider": "provider_a", "records": 5}); results.append(("POST enrichment-credits/record", r.status_code))
    r = client.get("/api/enrichment-credits/summary"); results.append(("GET enrichment-credits/summary", r.status_code))
    r = client.post("/api/enrichment-credits/check-budget", json={"provider": "provider_b", "records": 10}); results.append(("POST enrichment-credits/check-budget", r.status_code))
    r = client.post("/api/enrichment-credits/set-budget", json={"limit": 5000.0}); results.append(("POST enrichment-credits/set-budget", r.status_code))

    # --- Address Standardization ---
    r = client.post(f"/api/{session_id}/standardize-addresses"); results.append(("POST standardize-addresses", r.status_code))

    # --- Title Standardization ---
    r = client.post(f"/api/{session_id}/standardize-titles"); results.append(("POST standardize-titles", r.status_code))

    # --- Company Hierarchy ---
    r = client.post("/api/hierarchy/company", json={"company_id": "acme", "name": "Acme Corp", "domain": "acme.com", "employees": 500}); results.append(("POST hierarchy/company", r.status_code))
    r = client.post("/api/hierarchy/company", json={"company_id": "acme_sub", "name": "Acme Sub Inc", "domain": "sub.acme.com", "employees": 50}); results.append(("POST hierarchy/company sub", r.status_code))
    r = client.post("/api/hierarchy/relationship", json={"child_id": "acme_sub", "parent_id": "acme", "relationship": "subsidiary"}); results.append(("POST hierarchy/relationship", r.status_code))
    r = client.get("/api/hierarchy/tree/acme"); results.append(("GET hierarchy/tree", r.status_code))
    r = client.get("/api/hierarchy/stats"); results.append(("GET hierarchy/stats", r.status_code))

    # --- Catch-All Detection ---
    r = client.post(f"/api/{session_id}/catch-all-detection"); results.append(("POST catch-all-detection", r.status_code))

    # --- Bounce Prediction ---
    r = client.post(f"/api/{session_id}/bounce-prediction"); results.append(("POST bounce-prediction", r.status_code))
    r = client.post(f"/api/{session_id}/bounce-prediction/filter", json={"threshold": 0.9}); results.append(("POST bounce-prediction/filter", r.status_code))

    # --- Field Mapping ---
    r = client.post("/api/field-mapping/create", json={"mapping_id": "test_map", "name": "Test Map", "source_type": "csv", "dest_type": "hubspot", "field_map": {"email": "hs_email"}}); results.append(("POST field-mapping/create", r.status_code))
    r = client.get("/api/field-mapping/list"); results.append(("GET field-mapping/list", r.status_code))
    r = client.post(f"/api/{session_id}/field-mapping/apply", json={"field_map": {"email": "contact_email"}}); results.append(("POST field-mapping/apply", r.status_code))

    # --- Sync Conflict Resolution ---
    r = client.post("/api/sync-conflict/set-rule", json={"field": "email", "strategy": "source_wins"}); results.append(("POST sync-conflict/set-rule", r.status_code))
    r = client.get("/api/sync-conflict/rules"); results.append(("GET sync-conflict/rules", r.status_code))
    r = client.post("/api/sync-conflict/resolve", json={"source_record": {"email": "a@b.com", "name": "Alice"}, "crm_record": {"email": "old@b.com", "name": "Al"}}); results.append(("POST sync-conflict/resolve", r.status_code))

    # --- Visitor Tracking ---
    r = client.post("/api/visitor-tracking/track", json={"ip": "18.1.2.3", "page": "/pricing", "user_agent": "Mozilla/5.0"}); results.append(("POST visitor-tracking/track", r.status_code))
    r = client.get("/api/visitor-tracking/companies"); results.append(("GET visitor-tracking/companies", r.status_code))
    r = client.get("/api/visitor-tracking/dashboard"); results.append(("GET visitor-tracking/dashboard", r.status_code))
    r = client.get("/api/visitor-tracking/script"); results.append(("GET visitor-tracking/script", r.status_code))
    r = client.post("/api/visitor-tracking/target-account", json={"company": "Amazon/AWS"}); results.append(("POST visitor-tracking/target-account", r.status_code))

    # --- Pipeline Attribution ---
    r = client.post("/api/pipeline/opportunity", json={"opp_id": "opp1", "account": "Acme", "amount": 50000, "scores": {"icp": 85}, "signals": ["funding_event"]}); results.append(("POST pipeline/opportunity", r.status_code))
    r = client.post("/api/pipeline/opportunity/opp1/stage", json={"stage": "won"}); results.append(("POST pipeline/stage", r.status_code))
    r = client.get("/api/pipeline/attribution"); results.append(("GET pipeline/attribution", r.status_code))
    r = client.post("/api/pipeline/multi-touch/opp1", json={"model": "linear"}); results.append(("POST pipeline/multi-touch", r.status_code))

    # --- AI Research Agent ---
    r = client.post("/api/ai-research/company-brief", json={"name": "Acme Corp", "domain": "acme.com", "industry": "SaaS", "employees": 200}); results.append(("POST ai-research/company-brief", r.status_code))
    r = client.post("/api/ai-research/contact-brief", json={"contact": {"name": "Jane Doe", "title": "VP Sales", "company": "Acme"}}); results.append(("POST ai-research/contact-brief", r.status_code))
    r = client.get("/api/ai-research/briefs"); results.append(("GET ai-research/briefs", r.status_code))
    r = client.get("/api/ai-research/stats"); results.append(("GET ai-research/stats", r.status_code))

    # --- AI Email Writer ---
    r = client.post("/api/ai-email/generate", json={"prospect": {"first_name": "John", "company": "Acme", "title": "VP Marketing", "industry": "SaaS"}, "template": "cold_outreach"}); results.append(("POST ai-email/generate", r.status_code))
    r = client.post("/api/ai-email/sequence", json={"prospect": {"first_name": "Jane", "company": "Widget Corp", "title": "Director Sales"}}); results.append(("POST ai-email/sequence", r.status_code))
    r = client.get("/api/ai-email/templates"); results.append(("GET ai-email/templates", r.status_code))
    r = client.get("/api/ai-email/stats"); results.append(("GET ai-email/stats", r.status_code))

    # --- DNC List ---
    r = client.post("/api/dnc/add", json={"phone": "+14155551234", "registry": "internal"}); results.append(("POST dnc/add", r.status_code))
    r = client.post("/api/dnc/check", json={"phone": "+14155551234"}); results.append(("POST dnc/check", r.status_code))
    r = client.get("/api/dnc/registries"); results.append(("GET dnc/registries", r.status_code))
    r = client.get("/api/dnc/stats"); results.append(("GET dnc/stats", r.status_code))

    # --- Compliance Audit Trail ---
    r = client.post("/api/compliance-audit/log-access", json={"user": "admin", "action": "read", "resource": "contacts", "subject_id": "sub_1", "fields_accessed": ["email", "phone"]}); results.append(("POST compliance-audit/log-access", r.status_code))
    r = client.post("/api/compliance-audit/log-processing", json={"user": "system", "processing_type": "enrichment", "records": 100, "purpose": "sales_outreach", "legal_basis": "legitimate_interest"}); results.append(("POST compliance-audit/log-processing", r.status_code))
    r = client.get("/api/compliance-audit/report"); results.append(("GET compliance-audit/report", r.status_code))
    r = client.get("/api/compliance-audit/stats"); results.append(("GET compliance-audit/stats", r.status_code))

    # --- Weighted Distribution ---
    r = client.post("/api/distribution/add-rep", json={"rep_id": "rep1", "name": "Alice", "weight": 2.0}); results.append(("POST distribution/add-rep", r.status_code))
    r = client.post("/api/distribution/add-rep", json={"rep_id": "rep2", "name": "Bob", "weight": 1.0}); results.append(("POST distribution/add-rep 2", r.status_code))
    r = client.post("/api/distribution/assign", json={"lead": {"email": "test@example.com"}}); results.append(("POST distribution/assign", r.status_code))
    r = client.get("/api/distribution/preview/100"); results.append(("GET distribution/preview", r.status_code))
    r = client.get("/api/distribution/stats"); results.append(("GET distribution/stats", r.status_code))

    # --- Named Account Routing ---
    r = client.post("/api/named-routing/assign", json={"account_name": "Acme Corp", "rep_id": "rep1", "rep_name": "Alice"}); results.append(("POST named-routing/assign", r.status_code))
    r = client.post("/api/named-routing/route", json={"company": "Acme Corp", "email": "jane@acme.com"}); results.append(("POST named-routing/route", r.status_code))
    r = client.get("/api/named-routing/assignments"); results.append(("GET named-routing/assignments", r.status_code))
    r = client.get("/api/named-routing/stats"); results.append(("GET named-routing/stats", r.status_code))

    # --- Signal Scoring ---
    r = client.post("/api/signal-scoring/record", json={"account": "Acme Corp", "signal_type": "pricing_page_visit", "strength": 1.0}); results.append(("POST signal-scoring/record", r.status_code))
    r = client.post("/api/signal-scoring/record", json={"account": "Acme Corp", "signal_type": "demo_request", "strength": 1.5}); results.append(("POST signal-scoring/record 2", r.status_code))
    r = client.post("/api/signal-scoring/record", json={"account": "Acme Corp", "signal_type": "funding_event"}); results.append(("POST signal-scoring/record 3", r.status_code))
    r = client.get("/api/signal-scoring/score/Acme Corp"); results.append(("GET signal-scoring/score", r.status_code))
    r = client.get("/api/signal-scoring/surge"); results.append(("GET signal-scoring/surge", r.status_code))
    r = client.get("/api/signal-scoring/stats"); results.append(("GET signal-scoring/stats", r.status_code))
    r = client.post("/api/signal-scoring/bundle", json={"bundle_id": "hot_bundle", "name": "Hot Bundle", "required_signals": ["pricing_page_visit", "demo_request", "funding_event"], "min_count": 2}); results.append(("POST signal-scoring/bundle", r.status_code))

    # --- Next Best Action ---
    r = client.post("/api/next-best-action/recommend", json={"score": 85, "stage": "mql", "signals": ["pricing_page_visit"], "name": "John"}); results.append(("POST next-best-action/recommend", r.status_code))
    r = client.get("/api/next-best-action/rules"); results.append(("GET next-best-action/rules", r.status_code))
    r = client.get("/api/next-best-action/stats"); results.append(("GET next-best-action/stats", r.status_code))

    # --- A/B Testing ---
    r = client.post("/api/ab-test/create", json={"test_id": "prompt_test", "name": "Prompt A vs B", "variants": [{"id": "A", "config": {"prompt": "v1"}}, {"id": "B", "config": {"prompt": "v2"}}]}); results.append(("POST ab-test/create", r.status_code))
    r = client.get("/api/ab-test/prompt_test/variant?subject_id=user1"); results.append(("GET ab-test/variant", r.status_code))
    r = client.post("/api/ab-test/prompt_test/result", json={"variant_id": "A", "metric_value": 0.8, "converted": True}); results.append(("POST ab-test/result", r.status_code))
    r = client.get("/api/ab-test/prompt_test/results"); results.append(("GET ab-test/results", r.status_code))
    r = client.get("/api/ab-test/list"); results.append(("GET ab-test/list", r.status_code))
    r = client.get("/api/ab-test/stats"); results.append(("GET ab-test/stats", r.status_code))

    # --- AI ICP Definition ---
    r = client.post("/api/ai-icp/define", json={"description": "Mid-market SaaS companies, 50-500 employees, Series A-C, using HubSpot"}); results.append(("POST ai-icp/define", r.status_code))
    r = client.post("/api/ai-icp/score", json={"record": {"industry": "SaaS", "employees": 200, "tech_stack": ["hubspot"]}, "icp_id": "icp_1"}); results.append(("POST ai-icp/score", r.status_code))
    r = client.get("/api/ai-icp/profiles"); results.append(("GET ai-icp/profiles", r.status_code))

    # --- Data Health Center ---
    r = client.post(f"/api/{session_id}/health-center/scan"); results.append(("POST health-center/scan", r.status_code))
    r = client.get("/api/health-center/trend"); results.append(("GET health-center/trend", r.status_code))
    r = client.get("/api/health-center/stats"); results.append(("GET health-center/stats", r.status_code))

    # --- Before/After Preview ---
    r = client.get("/api/preview/list"); results.append(("GET preview/list", r.status_code))

    # --- Industry Classification ---
    r = client.post("/api/industry/classify", json={"industry": "Software as a Service"}); results.append(("POST industry/classify", r.status_code))
    r = client.post(f"/api/{session_id}/classify-industry"); results.append(("POST classify-industry", r.status_code))

    # --- Buyer Persona ---
    r = client.post("/api/buyer-persona/classify-single", json={"title": "VP of Engineering", "department": "Engineering"}); results.append(("POST buyer-persona/classify-single", r.status_code))
    r = client.post(f"/api/{session_id}/buyer-persona/classify"); results.append(("POST buyer-persona/classify", r.status_code))
    r = client.get("/api/buyer-persona/personas"); results.append(("GET buyer-persona/personas", r.status_code))

    # --- Enrichment History ---
    r = client.post("/api/enrichment-history/record", json={"record_id": "rec_001", "provider": "provider_a", "fields_enriched": ["company", "title"], "confidence": 0.9}); results.append(("POST enrichment-history/record", r.status_code))
    r = client.get("/api/enrichment-history/rec_001"); results.append(("GET enrichment-history/record", r.status_code))
    r = client.get("/api/enrichment-history/stats"); results.append(("GET enrichment-history/stats", r.status_code))

    # --- Formatting Rules ---
    r = client.post("/api/formatting-rules/add", json={"rule_id": "upper_state", "name": "Uppercase state", "field": "state", "condition": "not_empty", "condition_value": "", "action": "uppercase", "action_value": ""}); results.append(("POST formatting-rules/add", r.status_code))
    r = client.get("/api/formatting-rules/list"); results.append(("GET formatting-rules/list", r.status_code))
    r = client.get("/api/formatting-rules/stats"); results.append(("GET formatting-rules/stats", r.status_code))
    r = client.post(f"/api/{session_id}/formatting-rules/apply"); results.append(("POST formatting-rules/apply", r.status_code))

    # --- Ownership Transfer ---
    r = client.post("/api/ownership/assign", json={"record_id": "rec_001", "owner_id": "owner1", "reason": "manual"}); results.append(("POST ownership/assign", r.status_code))
    r = client.post("/api/ownership/assign", json={"record_id": "rec_002", "owner_id": "owner1"}); results.append(("POST ownership/assign 2", r.status_code))
    r = client.post("/api/ownership/bulk-transfer", json={"from_owner": "owner1", "to_owner": "owner2"}); results.append(("POST ownership/bulk-transfer", r.status_code))
    r = client.get("/api/ownership/stats"); results.append(("GET ownership/stats", r.status_code))
    r = client.get("/api/ownership/history"); results.append(("GET ownership/history", r.status_code))

    # --- Form Intelligence ---
    r = client.post("/api/forms/verify", json={"data": {"email": "john@acme.com", "first_name": "John", "last_name": "Doe"}}); results.append(("POST forms/verify", r.status_code))
    r = client.post("/api/forms/abandon", json={"data": {"email": "partial@test.com"}, "form_id": "demo", "fields_completed": ["email"]}); results.append(("POST forms/abandon", r.status_code))
    r = client.post("/api/forms/shorten", json={"known_fields": {"email": "john@acme.com", "company": "Acme", "first_name": "John"}}); results.append(("POST forms/shorten", r.status_code))
    r = client.post("/api/forms/score-lead", json={"submission": {"email": "vp@enterprise.com", "job_title": "VP Sales", "employees": 500}}); results.append(("POST forms/score-lead", r.status_code))
    r = client.get("/api/forms/stats"); results.append(("GET forms/stats", r.status_code))
    r = client.get("/api/forms/abandoned"); results.append(("GET forms/abandoned", r.status_code))

    # --- Phone Intelligence ---
    r = client.post("/api/phone-intel/analyze", json={"phone": "+14155551234"}); results.append(("POST phone-intel/analyze", r.status_code))
    r = client.post(f"/api/{session_id}/phone-intel/analyze"); results.append(("POST phone-intel/session", r.status_code))

    # --- Bulk Verification ---
    r = client.post("/api/bulk-verify/single", json={"email": "test@example.com"}); results.append(("POST bulk-verify/single", r.status_code))
    r = client.post("/api/bulk-verify/batch", json={"emails": ["test@example.com", "bad@", "hello@mailinator.com"], "phones": ["+14155551234", "123"]}); results.append(("POST bulk-verify/batch", r.status_code))
    r = client.post(f"/api/{session_id}/bulk-verify"); results.append(("POST bulk-verify/session", r.status_code))
    r = client.get("/api/bulk-verify/stats"); results.append(("GET bulk-verify/stats", r.status_code))

    # --- AI Quality Rules ---
    r = client.post(f"/api/{session_id}/ai-quality/generate"); results.append(("POST ai-quality/generate", r.status_code))
    r = client.post(f"/api/{session_id}/ai-quality/anomalies"); results.append(("POST ai-quality/anomalies", r.status_code))
    r = client.get("/api/ai-quality/rules"); results.append(("GET ai-quality/rules", r.status_code))
    r = client.get("/api/ai-quality/anomalies"); results.append(("GET ai-quality/anomalies", r.status_code))

    # --- Right to Deletion ---
    r = client.post("/api/deletion/submit", json={"subject_id": "user_12345", "email": "user@example.com", "reason": "gdpr_article_17"}); results.append(("POST deletion/submit", r.status_code))
    del_request_id = r.json().get("request_id", "")
    r = client.get(f"/api/deletion/{del_request_id}"); results.append(("GET deletion/request", r.status_code))
    r = client.post(f"/api/deletion/{del_request_id}/process"); results.append(("POST deletion/process", r.status_code))
    r = client.post(f"/api/deletion/{del_request_id}/verify"); results.append(("POST deletion/verify", r.status_code))
    r = client.get("/api/deletion/list"); results.append(("GET deletion/list", r.status_code))
    r = client.get("/api/deletion/stats"); results.append(("GET deletion/stats", r.status_code))

    # --- Multi-Model Management ---
    r = client.get("/api/models/list"); results.append(("GET models/list", r.status_code))
    r = client.get("/api/models/active"); results.append(("GET models/active", r.status_code))
    r = client.get("/api/models/stats"); results.append(("GET models/stats", r.status_code))
    r = client.get("/api/models/usage"); results.append(("GET models/usage", r.status_code))
    r = client.post("/api/models/add", json={"model_id": "custom_llm", "name": "Custom LLM", "provider": "custom", "endpoint": "http://localhost:8080/v1/generate", "model_name": "my-model", "type": "local", "capabilities": ["text_generation"]}); results.append(("POST models/add", r.status_code))
    r = client.post("/api/models/set-default", json={"model_id": "ollama_llama"}); results.append(("POST models/set-default", r.status_code))
    r = client.post("/api/models/activate", json={"model_id": "openai_gpt4"}); results.append(("POST models/activate", r.status_code))
    r = client.post("/api/models/deactivate", json={"model_id": "openai_gpt4"}); results.append(("POST models/deactivate", r.status_code))
    r = client.post("/api/models/record-usage", json={"model_id": "ollama_llama", "tokens": 500, "latency_ms": 120, "success": True}); results.append(("POST models/record-usage", r.status_code))
    r = client.get("/api/models/ollama_llama"); results.append(("GET models/specific", r.status_code))

    # --- Tech Change Detection ---
    r = client.post("/api/tech-changes/snapshot", json={"company": "Acme Corp", "technologies": ["hubspot", "salesforce", "slack"]}); results.append(("POST tech-changes/snapshot 1", r.status_code))
    r = client.post("/api/tech-changes/watch", json={"technology": "hubspot"}); results.append(("POST tech-changes/watch", r.status_code))
    r = client.post("/api/tech-changes/snapshot", json={"company": "Acme Corp", "technologies": ["hubspot", "salesforce", "slack", "gong"]}); results.append(("POST tech-changes/snapshot 2", r.status_code))
    r = client.get("/api/tech-changes/company/Acme Corp"); results.append(("GET tech-changes/company", r.status_code))
    r = client.get("/api/tech-changes/recent"); results.append(("GET tech-changes/recent", r.status_code))
    r = client.get("/api/tech-changes/signals"); results.append(("GET tech-changes/signals", r.status_code))
    r = client.get("/api/tech-changes/adopters/gong"); results.append(("GET tech-changes/adopters", r.status_code))
    r = client.get("/api/tech-changes/stats"); results.append(("GET tech-changes/stats", r.status_code))

    # --- Cross-Device Identity Stitching ---
    r = client.post("/api/cross-device/record", json={"identifier": "user@example.com", "type": "email", "context": {"source": "form"}}); results.append(("POST cross-device/record", r.status_code))
    r = client.post("/api/cross-device/record", json={"identifier": "device_abc123", "type": "cookie"}); results.append(("POST cross-device/record 2", r.status_code))
    r = client.post("/api/cross-device/stitch", json={"identifier_a": "user@example.com", "type_a": "email", "identifier_b": "device_abc123", "type_b": "cookie", "confidence": 0.95}); results.append(("POST cross-device/stitch", r.status_code))
    r = client.post("/api/cross-device/resolve", json={"identifier": "user@example.com", "type": "email"}); results.append(("POST cross-device/resolve", r.status_code))
    r = client.get("/api/cross-device/stats"); results.append(("GET cross-device/stats", r.status_code))
    r = client.get("/api/cross-device/log"); results.append(("GET cross-device/log", r.status_code))

    # --- Hiring Signals ---
    r = client.post("/api/hiring-signals/record", json={"company": "TechCo", "title": "VP of Engineering", "department": "engineering"}); results.append(("POST hiring-signals/record", r.status_code))
    r = client.post("/api/hiring-signals/batch", json={"postings": [{"company": "TechCo", "title": "Senior Software Engineer"}, {"company": "TechCo", "title": "Staff Engineer"}, {"company": "TechCo", "title": "DevOps Lead"}]}); results.append(("POST hiring-signals/batch", r.status_code))
    r = client.get("/api/hiring-signals/company/TechCo"); results.append(("GET hiring-signals/company", r.status_code))
    r = client.get("/api/hiring-signals/signals"); results.append(("GET hiring-signals/signals", r.status_code))
    r = client.get("/api/hiring-signals/surges"); results.append(("GET hiring-signals/surges", r.status_code))
    r = client.get("/api/hiring-signals/stats"); results.append(("GET hiring-signals/stats", r.status_code))

    # --- Competitor Intelligence ---
    r = client.post("/api/competitors/add", json={"company": "Acme Corp", "competitor": "Rival Inc", "segment": "CRM"}); results.append(("POST competitors/add", r.status_code))
    r = client.post("/api/competitors/add", json={"company": "Acme Corp", "competitor": "Other Co", "segment": "CRM"}); results.append(("POST competitors/add 2", r.status_code))
    r = client.post("/api/competitors/signal", json={"company": "Rival Inc", "signal_type": "product_launch", "description": "Launched new AI feature"}); results.append(("POST competitors/signal", r.status_code))
    r = client.get("/api/competitors/company/Acme Corp"); results.append(("GET competitors/company", r.status_code))
    r = client.get("/api/competitors/displacement/Rival Inc"); results.append(("GET competitors/displacement", r.status_code))
    r = client.get("/api/competitors/segments"); results.append(("GET competitors/segments", r.status_code))
    r = client.get("/api/competitors/stats"); results.append(("GET competitors/stats", r.status_code))

    # --- CSV Enrichment Pipeline ---
    r = client.post("/api/csv-enrichment/enrich", json={"csv": "email,name\njohn@acme.com,John Smith\njane@test.io,Jane Doe", "steps": ["normalize", "country"]}); results.append(("POST csv-enrichment/enrich", r.status_code))
    r = client.post(f"/api/{session_id}/csv-enrichment/pipeline", json={"steps": ["normalize", "country"]}); results.append(("POST csv-enrichment/pipeline", r.status_code))
    r = client.get("/api/csv-enrichment/stats"); results.append(("GET csv-enrichment/stats", r.status_code))

    # --- Org Chart ---
    r = client.post("/api/org-chart/add-person", json={"person_id": "p1", "name": "Alice CEO", "title": "CEO", "company": "Acme Corp", "department": "Executive"}); results.append(("POST org-chart/add-person 1", r.status_code))
    r = client.post("/api/org-chart/add-person", json={"person_id": "p2", "name": "Bob CTO", "title": "CTO", "company": "Acme Corp", "department": "Engineering", "reports_to": "p1"}); results.append(("POST org-chart/add-person 2", r.status_code))
    r = client.post("/api/org-chart/add-person", json={"person_id": "p3", "name": "Carol Eng", "title": "Senior Engineer", "company": "Acme Corp", "department": "Engineering", "reports_to": "p2"}); results.append(("POST org-chart/add-person 3", r.status_code))
    r = client.get("/api/org-chart/company/Acme Corp"); results.append(("GET org-chart/company", r.status_code))
    r = client.get("/api/org-chart/departments/Acme Corp"); results.append(("GET org-chart/departments", r.status_code))
    r = client.get("/api/org-chart/decision-makers/Acme Corp"); results.append(("GET org-chart/decision-makers", r.status_code))
    r = client.get("/api/org-chart/reports/p2"); results.append(("GET org-chart/reports", r.status_code))
    r = client.get("/api/org-chart/chain/p3"); results.append(("GET org-chart/chain", r.status_code))
    r = client.get("/api/org-chart/stats"); results.append(("GET org-chart/stats", r.status_code))

    # --- Compliance Documentation ---
    r = client.post("/api/compliance-docs/privacy-policy", json={"company_name": "Acme Corp", "data_types": ["email", "name", "phone"], "jurisdictions": ["GDPR", "CCPA"]}); results.append(("POST compliance-docs/privacy-policy", r.status_code))
    r = client.post("/api/compliance-docs/dpa", json={"controller": "Acme Corp", "processor": "DataEngine Inc"}); results.append(("POST compliance-docs/dpa", r.status_code))
    r = client.post("/api/compliance-docs/security-controls", json={}); results.append(("POST compliance-docs/security-controls", r.status_code))
    r = client.get("/api/compliance-docs/list"); results.append(("GET compliance-docs/list", r.status_code))
    r = client.get("/api/compliance-docs/stats"); results.append(("GET compliance-docs/stats", r.status_code))

    return results


def test_every_endpoint_answers_200():
    results = call_every_endpoint()
    failed = [(name, status) for name, status in results if status != 200]
    assert len(results) > 300, "the endpoint list shrank unexpectedly"
    assert not failed, f"{len(failed)} endpoints did not answer 200: {failed}"


if __name__ == "__main__":
    outcome = call_every_endpoint()
    passed = sum(1 for _, status in outcome if status == 200)
    print(f"=== RESULTS: {passed}/{len(outcome)} passed ===")
    for name, status in outcome:
        if status != 200:
            print(f"  {name} -> {status}")
