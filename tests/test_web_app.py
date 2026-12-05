"""The web app as a stranger meets it: uploads, every stage, downloads, errors. Runs offline."""

import io
import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from engine.web.app import MAX_ROWS, app

STAGES = ["normalize", "phone", "deduplicate", "validate", "enrich", "classify", "score",
          "compliance", "icp", "lead-to-account", "monitor", "health"]


def upload(client, name, content, content_type="text/csv"):
    return client.post("/api/upload", files={"file": (name, content, content_type)})


@pytest.fixture()
def session(client, handmade_csv):
    response = upload(client, "handmade.csv", handmade_csv.read_bytes())
    assert response.status_code == 200, response.text
    return response.json()["session_id"]


def error_of(response):
    body = response.json()
    assert body["status"] == "error"
    assert isinstance(body["error"], str) and body["error"]
    return body["error"]


# ---- first screen -------------------------------------------------------------------

def test_home_page_is_served_and_has_no_inline_event_handlers(client):
    page = client.get("/")
    assert page.status_code == 200
    assert "<title>Forge: AI-Data Governance Engine</title>" in page.text
    assert "onclick=" not in page.text
    assert "Nothing is sent to external servers" not in page.text     # this claim was false


def test_status_says_what_is_on_and_off_without_any_keys(client):
    status = client.get("/api/status").json()
    assert status["no_keys_needed"] is True
    assert status["optional_steps"]["local_llm"]["on"] is False
    assert "Rules are used instead" in status["optional_steps"]["local_llm"]["detail"]
    assert status["optional_steps"]["smtp_mailbox_probe"]["on"] is False
    assert status["limits"]["max_rows"] == MAX_ROWS
    assert "memory" in status["data_handling"]


def test_api_docs_and_openapi_are_served(client):
    assert client.get("/docs").status_code == 200
    paths = client.get("/openapi.json").json()["paths"]
    assert "/api/upload" in paths and "/api/{session_id}/download" in paths


# ---- uploads that must fail with a plain message ------------------------------------

@pytest.mark.parametrize("name, content, status, words", [
    ("notes.pdf", b"%PDF-1.4", 415, "not a supported file type"),
    ("empty.csv", b"", 400, "is empty"),
    ("blank.csv", b"   \n  \n", 400, "is empty"),
    ("headers.csv", b"email,first_name\n", 400, "no data rows"),
    ("zip.csv", bytes([0x50, 0x4B, 3, 4, 0, 0, 255, 254]), 400, "not a text file"),
    ("bad.json", b'{"a": 1', 400, "not valid JSON"),
    ("object.json", b'{"a": 1}', 400, "list of records"),
    ("fake.xlsx", b"not a workbook", 400, "Excel workbook"),
])
def test_bad_uploads_get_a_plain_answer(client, name, content, status, words):
    response = upload(client, name, content)
    assert response.status_code == status
    assert words in error_of(response)


def test_upload_without_a_file(client):
    response = client.post("/api/upload")
    assert response.status_code == 422
    assert "file" in error_of(response)


def test_too_many_rows_is_refused_with_the_limit_and_a_way_forward(client):
    content = b"email\n" + b"a@x.example\n" * (MAX_ROWS + 1)
    response = upload(client, "big.csv", content)
    assert response.status_code == 413
    assert f"{MAX_ROWS:,}" in error_of(response)
    assert "forge run" in error_of(response)


def test_a_file_over_the_size_limit_is_refused(client):
    content = b"email,notes\n" + (b"a@x.example," + b"x" * 1000 + b"\n") * 11000    # about 11 MB
    response = upload(client, "huge.csv", content)
    assert response.status_code == 413
    assert "MB limit" in error_of(response)


def test_a_failed_upload_leaves_no_session_behind(client):
    upload(client, "empty.csv", b"")
    assert client.get("/api/sessions").json()["sessions"] == []


# ---- uploads that must work ---------------------------------------------------------

def test_upload_returns_profile_preview_and_session(client, handmade_csv):
    body = upload(client, "handmade.csv", handmade_csv.read_bytes()).json()
    assert body["records"] == 13
    assert body["fields"] == 11
    assert body["filename"] == "handmade.csv"
    assert len(body["session_id"]) == 16
    assert body["profile"]["columns"]["email"]["null_count"] == 1
    assert len(body["preview"]) == 10
    assert body["notes"] == []


def test_a_list_with_unrelated_columns_loads_and_says_what_is_missing(client):
    body = upload(client, "stock.csv", b"sku,price\nA1,10\nB2,20\n").json()
    assert body["records"] == 2
    assert any("No email column" in note for note in body["notes"])
    assert any("No name or company column" in note for note in body["notes"])
    # every stage still answers: nothing crashes on a list it cannot do much with
    for stage in STAGES:
        response = client.post(f"/api/{body['session_id']}/{stage}")
        assert response.status_code == 200, f"{stage}: {response.text[:300]}"
        assert response.json()["status"] == "ok"


def test_crm_style_headers_are_renamed_and_the_user_is_told(client):
    content = (b"First Name,Last Name,Email Address,Company Name,Job Title\n"
               b"Asha,Verma,asha@northwind-demo.example,Northwind Demo Inc.,VP Sales\n")
    body = upload(client, "crm.csv", content).json()
    assert body["columns"] == ["first_name", "last_name", "email", "company", "title"]
    assert body["renamed_columns"]["Job Title"] == "title"
    assert any("Column names were standardised" in note for note in body["notes"])


def test_json_and_excel_uploads(client):
    rows = [{"email": "a@x.example", "first_name": "Asha"}, {"email": "b@x.example", "first_name": "Ben"}]
    assert upload(client, "list.json", json.dumps(rows).encode(), "application/json").json()["records"] == 2
    buffer = io.BytesIO()
    pd.DataFrame(rows).to_excel(buffer, index=False)
    assert upload(client, "list.xlsx", buffer.getvalue(), "application/octet-stream").json()["records"] == 2


def test_sample_list_loads_and_is_fictional(client):
    body = client.post("/api/load-sample").json()
    assert body["records"] == 200
    session_id = body["session_id"]
    data = client.get(f"/api/{session_id}/download?format=json").json()
    domains = {str(row.get("email", "")).split("@")[-1].strip().lower() for row in data if row.get("email")}
    real = {d for d in domains if "." in d and not d.endswith(".example") and d != "mailinator.com"}
    assert real == set(), f"sample data must only use .example domains, found {real}"


# ---- the stages ---------------------------------------------------------------------

def test_every_stage_runs_in_order_and_says_what_it_did(client, session):
    seen = {}
    for stage in STAGES:
        response = client.post(f"/api/{session}/{stage}")
        assert response.status_code == 200, f"{stage}: {response.text[:300]}"
        body = response.json()
        assert body["status"] == "ok"
        assert isinstance(body["notes"], list)
        assert "elapsed_seconds" in body
        seen[stage] = body

    assert seen["normalize"]["total_values_changed"] > 0
    assert {"field", "before", "after"} <= set(seen["normalize"]["examples"][0])
    assert seen["phone"]["valid_phones"] == 10 and seen["phone"]["invalid_phones"] == 0
    assert seen["deduplicate"]["stats"]["records_before"] == 13
    assert seen["deduplicate"]["records_after"] == 10
    assert seen["deduplicate"]["duplicates_found"] == 3
    assert len(seen["deduplicate"]["review_queue"]) == 1
    assert seen["validate"]["validation_summary"] == {"unknown": 6, "missing": 1, "role-based": 1,
                                                      "disposable": 1, "invalid": 1}
    assert any("DNS could not be reached" in note for note in seen["validate"]["notes"])
    assert seen["enrich"]["domains_checked"] == 0
    assert any("example or test domain" in note for note in seen["enrich"]["notes"])
    assert seen["classify"]["titles_classified"] == 10
    assert seen["classify"]["llm"] == "off"
    assert any("LLM step is off" in note for note in seen["classify"]["notes"])
    assert sum(seen["score"]["tier_distribution"].values()) == 10
    assert seen["compliance"]["report"]["gdpr_records"] == 4
    assert sum(seen["icp"]["tier_distribution"].values()) == 10
    assert seen["lead-to-account"]["unique_accounts"] == 3
    assert seen["monitor"]["date_column"] == "last_modified"
    assert seen["health"]["health"]["not_measured"] == {}
    assert seen["health"]["stages_completed"][-1] == "health"


def test_stages_can_run_in_any_order_and_twice(client, session):
    for stage in ["health", "score", "icp", "deduplicate", "deduplicate", "normalize", "normalize", "validate"]:
        response = client.post(f"/api/{session}/{stage}")
        assert response.status_code == 200, f"{stage}: {response.text[:300]}"
    data = client.get(f"/api/{session}/data").json()
    assert data["records"] == 10
    assert not [c for c in data["columns"] if c.endswith(("_normalized_normalized", "_canonical_canonical"))]


def test_run_all_reports_every_step(client, session):
    body = client.post(f"/api/{session}/run-all").json()
    assert body["pipeline_complete"] is True
    assert body["errors"] == {} or body["errors"] == []
    assert body["steps_completed"] == body["steps_total"]
    assert body["final_records"] == 10
    assert body["dedup"]["records_merged"] == 3
    assert body["health"]["grade"] in {"A", "B", "C", "D", "F"}
    assert any("LLM" in note for note in body["notes"])


def test_health_before_any_stage_marks_parts_as_not_measured(client, session):
    health = client.post(f"/api/{session}/health").json()["health"]
    assert health["validity"] is None
    assert "validity" in health["not_measured"]


# ---- review queue -------------------------------------------------------------------

def test_review_queue_merge_really_merges(client, session):
    for stage in ("normalize", "phone", "deduplicate"):
        client.post(f"/api/{session}/{stage}")
    pending = client.get(f"/api/{session}/review-queue").json()["pending"]
    assert len(pending) == 1
    item = pending[0]

    bad = client.post(f"/api/{session}/review-queue/decide", json={"id": item["id"], "decision": "maybe"})
    assert bad.status_code == 400 and "merged, not_duplicate, skipped" in error_of(bad)
    unknown = client.post(f"/api/{session}/review-queue/decide", json={"id": "nope", "decision": "merged"})
    assert unknown.status_code == 400

    done = client.post(f"/api/{session}/review-queue/decide", json={"id": item["id"], "decision": "merged"}).json()
    assert done["merged"] is True
    assert (done["records_before"], done["records_after"]) == (10, 9)
    assert client.get(f"/api/{session}/review-queue").json()["pending"] == []
    assert client.get(f"/api/{session}/data").json()["records"] == 9


def test_review_queue_keep_both_changes_nothing(client, session):
    for stage in ("normalize", "phone", "deduplicate"):
        client.post(f"/api/{session}/{stage}")
    item = client.get(f"/api/{session}/review-queue").json()["pending"][0]
    done = client.post(f"/api/{session}/review-queue/decide",
                       json={"id": item["id"], "decision": "not_duplicate"}).json()
    assert done["merged"] is False
    assert client.get(f"/api/{session}/data").json()["records"] == 10
    # the pair is not offered again when the stage is run a second time
    again = client.post(f"/api/{session}/deduplicate").json()
    assert again["review_queue"] == []


# ---- undo ---------------------------------------------------------------------------

def test_undo_steps_back_exactly_one_change(client, session):
    # Regression: only two stages saved a snapshot, so an undo after any later step
    # threw away the deduplication as well.
    for stage in ("normalize", "phone", "deduplicate"):
        client.post(f"/api/{session}/{stage}")
    columns_before_score = client.get(f"/api/{session}/data").json()["columns"]
    client.post(f"/api/{session}/score")
    assert "composite" in client.get(f"/api/{session}/data").json()["columns"]

    undone = client.post(f"/api/{session}/undo").json()
    assert undone["status"] == "ok" and undone["operation_undone"] == "score"
    after_undo = client.get(f"/api/{session}/data").json()
    assert after_undo["records"] == 10                      # the merge of duplicates is still there
    assert after_undo["columns"] == columns_before_score    # only the scoring is gone

    redone = client.post(f"/api/{session}/redo").json()
    assert redone["status"] == "ok"
    assert "composite" in client.get(f"/api/{session}/data").json()["columns"]


def test_undo_after_a_review_merge_brings_back_the_merged_record(client, session):
    for stage in ("normalize", "phone", "deduplicate"):
        client.post(f"/api/{session}/{stage}")
    item = client.get(f"/api/{session}/review-queue").json()["pending"][0]
    client.post(f"/api/{session}/review-queue/decide", json={"id": item["id"], "decision": "merged"})
    assert client.get(f"/api/{session}/data").json()["records"] == 9

    assert client.post(f"/api/{session}/undo").json()["status"] == "ok"
    assert client.get(f"/api/{session}/data").json()["records"] == 10


def test_a_step_that_changes_nothing_adds_no_undo_step(client, session):
    client.post(f"/api/{session}/normalize")
    steps = len(client.get(f"/api/{session}/history").json()["history"])
    client.post(f"/api/{session}/normalize")   # second run finds nothing to clean
    assert len(client.get(f"/api/{session}/history").json()["history"]) == steps


# ---- downloads ----------------------------------------------------------------------

def test_downloads_in_three_formats(client, session):
    for stage in ("normalize", "phone", "deduplicate", "validate", "score"):
        client.post(f"/api/{session}/{stage}")

    csv_file = client.get(f"/api/{session}/download?format=csv")
    assert csv_file.status_code == 200
    assert csv_file.headers["content-disposition"] == 'attachment; filename="cleaned_handmade.csv"'
    table = pd.read_csv(io.BytesIO(csv_file.content))
    assert len(table) == 10
    assert {"first_name", "email", "email_normalized", "title_standardized", "phone_e164", "tier"} <= set(table.columns)
    assert csv_file.content.startswith(b"\xef\xbb\xbf")        # opens cleanly in Excel

    json_file = client.get(f"/api/{session}/download?format=json")
    assert len(json_file.json()) == 10
    assert "NaN" not in json_file.text

    excel_file = client.get(f"/api/{session}/download?format=xlsx")
    assert len(pd.read_excel(io.BytesIO(excel_file.content))) == 10

    bad = client.get(f"/api/{session}/download?format=pdf")
    assert bad.status_code == 400 and "csv, json or xlsx" in error_of(bad)


def test_download_default_is_csv(client, session):
    response = client.get(f"/api/{session}/download")
    assert response.status_code == 200
    assert "text/csv" in response.headers["content-type"]


def test_audit_log_lists_changes_and_downloads(client, session):
    for stage in ("normalize", "phone", "validate"):
        client.post(f"/api/{session}/{stage}")
    audit = client.get(f"/api/{session}/audit").json()
    assert audit["summary"]["total_changes"] > 0
    assert {"field", "old_value", "new_value"} <= set(audit["entries"][0])
    download = client.get(f"/api/{session}/audit?download=true")
    assert "attachment" in download.headers["content-disposition"]


# ---- errors -------------------------------------------------------------------------

def test_unknown_session_is_a_404_that_explains_itself(client):
    for method, path in (("post", "/api/0000000000000000/normalize"), ("get", "/api/0000000000000000/data"),
                         ("get", "/api/0000000000000000/download")):
        response = getattr(client, method)(path)
        assert response.status_code == 404
        assert "Session not found" in error_of(response)


def test_unknown_endpoint_points_to_the_docs(client):
    response = client.get("/api/nope")
    assert response.status_code == 404
    assert "/docs" in error_of(response)


def test_broken_json_body_is_a_400(client):
    response = client.post("/api/ai-icp/define", content="{not json", headers={"content-type": "application/json"})
    assert response.status_code == 400
    assert "not valid JSON" in error_of(response)


def test_a_json_list_where_an_object_is_expected_is_a_400(client):
    response = client.post("/api/webhook/enrich", json=[1, 2, 3])
    assert response.status_code == 400


def test_errors_are_always_json_never_a_stack_trace(client, session):
    for method, path, body in (
        ("post", f"/api/{session}/segment", {"rules": "not a list"}),
        ("post", f"/api/{session}/column-mapping", {"mappings": 5}),
        ("post", "/api/compare", {"session_ids": "x"}),
        ("post", "/api/scheduler/create", {"name": None, "operations": 7}),
    ):
        response = getattr(client, method)(path, json=body)
        assert response.status_code < 500, f"{path}: {response.status_code} {response.text[:200]}"
        assert response.headers["content-type"].startswith("application/json")
        assert "Traceback" not in response.text


# ---- sessions stay private ----------------------------------------------------------

def test_one_visitor_cannot_list_another_visitors_sessions(session, client):
    mine = client.get("/api/sessions").json()["sessions"]
    assert [s["session_id"] for s in mine] == [session]
    with TestClient(app, raise_server_exceptions=False) as stranger:
        theirs = stranger.get("/api/sessions").json()
        assert theirs["sessions"] == []


def test_two_visitors_do_not_share_working_state(client, handmade_csv):
    # Regression: managers such as the review queue were shared by every visitor.
    first = upload(client, "handmade.csv", handmade_csv.read_bytes()).json()["session_id"]
    for stage in ("normalize", "phone", "deduplicate"):
        client.post(f"/api/{first}/{stage}")
    with TestClient(app, raise_server_exceptions=False) as stranger:
        second = upload(stranger, "other.csv", b"email,first_name\nzed@x.example,Zed\n").json()["session_id"]
        stranger.post(f"/api/{second}/deduplicate")
        assert stranger.get(f"/api/{second}/review-queue").json()["pending"] == []
        assert stranger.get(f"/api/{second}/data").json()["records"] == 1
    assert len(client.get(f"/api/{first}/review-queue").json()["pending"]) == 1
    assert client.get(f"/api/{first}/data").json()["records"] == 10


# ---- toolkit endpoints say what went wrong ------------------------------------------

def test_bulk_update_on_a_missing_field_is_an_error_not_a_quiet_ok(client, session):
    # Regression: this answered {"status": "ok", "records_affected": 0} and hid the reason.
    missing = client.post(f"/api/{session}/bulk/update", json={"field": "no_such_field", "value": "x",
                                                               "condition": {"field": "nope", "operator": "equals", "value": 1}})
    assert missing.status_code == 400
    assert error_of(missing)

    good = client.post(f"/api/{session}/bulk/update", json={"field": "industry", "value": "Software"})
    assert good.status_code == 200 and good.json()["records_affected"] == 13
    # the earlier problem is not repeated on a later, good request
    assert "problems" not in good.json()


def test_bulk_clear_of_a_field_that_does_not_exist_clears_nothing_and_says_so(client, session):
    # Regression: this answered "records_affected": 13 although no cell was cleared.
    missing = client.post(f"/api/{session}/bulk/clear", json={"fields": ["notes"]})
    assert missing.status_code == 400 and "notes" in error_of(missing)

    mixed = client.post(f"/api/{session}/bulk/clear", json={"fields": ["industry", "notes"]}).json()
    assert mixed["records_affected"] == 13
    assert mixed["problems"] == ["Skipped, not a column: notes"]
    rows = client.get(f"/api/{session}/download?format=json").json()
    assert all(row["industry"] is None for row in rows)


def test_dynamic_score_with_an_unknown_profile_is_an_error(client, session):
    response = client.post(f"/api/{session}/dynamic-score", json={"profile": "no-such-profile"})
    assert response.status_code == 400
    assert "Unknown scoring profile" in error_of(response)


def test_suppression_add_counts_what_was_really_added(client):
    # Regression: "added" was the length of the list sent, blanks and unknown list types included.
    added = client.post("/api/suppression/add", json={"emails": ["a@x.example", "", None, "b@x.example"],
                                                      "type": "optout", "reason": "asked by phone"}).json()
    assert (added["added"], added["skipped"]) == (2, 2)
    entries = client.get("/api/suppression/list").json()["entries"]
    assert {e["email"] for e in entries} == {"a@x.example", "b@x.example"}
    assert all(e["reason"] == "asked by phone" for e in entries)

    unknown = client.post("/api/suppression/add", json={"emails": ["c@x.example"], "type": "blocklist"})
    assert unknown.status_code == 400 and "bounce, optout or complaint" in error_of(unknown)


def test_export_format_offers_every_format_its_summary_lists(client, session):
    summary = client.post(f"/api/{session}/export-format", json={"format": "summary"}).json()
    for name in summary["available_formats"]:
        response = client.post(f"/api/{session}/export-format", json={"format": name})
        assert response.status_code == 200, name
    unknown = client.post(f"/api/{session}/export-format", json={"format": "parquet"})
    assert unknown.status_code == 400 and "webhook" in error_of(unknown)


def test_catch_all_guess_needs_real_addresses(client):
    # Regression: with only a domain, made-up mailbox names were fed to the detector.
    alone = client.post("/api/catch-all-detect", json={"domain": "northwind-demo.example"}).json()
    assert alone["prediction"] == "unknown" and alone["is_catch_all"] is None
    assert "at least 3 addresses" in alone["reason"]

    emails = [f"{name}@northwind-demo.example" for name in ("asha.verma", "ben.cole", "cara.diaz", "dev.shah")]
    judged = client.post("/api/catch-all-detect", json={"domain": "northwind-demo.example", "emails": emails}).json()
    assert judged["addresses_used"] == 4
    assert judged["prediction"] != "unknown"


def test_a_bad_budget_value_is_refused(client):
    assert client.post("/api/enrichment-credits/set-budget", json={"limit": 50}).json()["budget_limit"] == 50
    bad = client.post("/api/enrichment-credits/set-budget", json={"limit": "lots"})
    assert bad.status_code == 400 and "number" in error_of(bad)


# ---- route order --------------------------------------------------------------------

def test_fixed_paths_are_not_swallowed_by_session_paths(client):
    # Regression: /api/webhook/enrich was unreachable because /api/{session_id}/enrich came first.
    response = client.post("/api/webhook/enrich", json={"email": " ASHA@Northwind-Demo.example ", "title": "vp sales"})
    assert response.status_code == 200
    record = response.json()["enriched_record"]
    assert record["email_normalized"] == "asha@northwind-demo.example"
    assert record["title_standardized"] == "Vice President of Sales"
    assert client.post("/api/webhook/enrich", json={}).status_code == 400


def test_no_two_routes_share_a_method_and_path():
    seen = {}
    for route in app.router.routes:
        for method in getattr(route, "methods", None) or []:
            if method in ("HEAD", "OPTIONS"):
                continue
            key = (method, route.path)
            assert key not in seen, f"registered twice: {key}"
            seen[key] = True
