"""The command line, the MCP server and the DNS helper. Runs offline (see conftest.py)."""

import json

import pandas as pd
import pytest
from typer.testing import CliRunner

from engine import dnsutil, mcp_server
from engine.cli import app as cli
from engine.sample import generate_sample, is_bundled_sample, load_sample

runner = CliRunner()


def forge(*args):
    return runner.invoke(cli, [str(a) for a in args])


# ---- command line -------------------------------------------------------------------

def test_help_lists_every_command():
    result = forge("--help")
    assert result.exit_code == 0
    for command in ("run", "profile", "score", "validate", "monitor", "sample"):
        assert command in result.output


def test_run_writes_the_cleaned_list_and_its_companions(handmade_csv, tmp_path):
    out = tmp_path / "out"
    result = forge("run", handmade_csv, "--output-dir", out)
    assert result.exit_code == 0, result.output
    assert sorted(p.name for p in out.iterdir()) == [
        "audit_log.json", "cleaned_handmade_leads.csv", "dashboard.html", "review_queue.json"]

    cleaned = pd.read_csv(out / "cleaned_handmade_leads.csv")
    assert len(cleaned) == 10                                   # 13 in, 3 merged
    assert {"email_normalized", "title_standardized", "phone_e164", "tier", "composite"} <= set(cleaned.columns)

    queue = json.loads((out / "review_queue.json").read_text(encoding="utf-8"))
    pairs = queue["pairs"] if isinstance(queue, dict) else queue
    assert len(pairs) == 1

    audit = json.loads((out / "audit_log.json").read_text(encoding="utf-8"))
    assert audit
    assert "<html" in (out / "dashboard.html").read_text(encoding="utf-8").lower()


def test_run_full_works_offline_and_says_which_steps_were_off(handmade_csv, tmp_path):
    result = forge("run", handmade_csv, "--full", "--llm", "--output-dir", tmp_path / "out")
    assert result.exit_code == 0, result.output
    assert "Optional steps that were off or could not run" in result.output
    assert "LLM" in result.output
    assert "DNS could not be reached" in result.output
    assert "Traceback" not in result.output


@pytest.mark.parametrize("make, words", [
    (lambda tmp: tmp / "nope.csv", "File not found"),
    (lambda tmp: _write(tmp / "empty.csv", ""), "empty"),
    (lambda tmp: _write(tmp / "headers.csv", "email,first_name\n"), "no data rows"),
    (lambda tmp: _write(tmp / "notes.pdf", "%PDF"), "Unsupported format"),
])
def test_bad_input_stops_with_one_plain_line(tmp_path, make, words):
    result = forge("run", make(tmp_path), "--output-dir", tmp_path / "out")
    assert result.exit_code == 1
    assert words in result.output
    assert "Traceback" not in result.output


def _write(path, text):
    path.write_text(text, encoding="utf-8")
    return path


def test_missing_config_file_is_reported(handmade_csv, tmp_path):
    result = forge("run", handmade_csv, "--config", tmp_path / "nope.yaml")
    assert result.exit_code == 1
    assert "Config file not found" in result.output


def test_profile_score_validate_and_monitor_commands(handmade_csv):
    assert "Total records" in forge("profile", handmade_csv).output
    assert "COMPOSITE" in forge("score", handmade_csv).output
    validate = forge("validate", handmade_csv)
    assert validate.exit_code == 0 and "disposable: 1" in validate.output
    monitor = forge("monitor", handmade_csv)
    assert monitor.exit_code == 0 and "Stale" in monitor.output


def test_sample_command_writes_the_fictional_list(tmp_path):
    target = tmp_path / "my_sample.csv"
    result = forge("sample", target)
    assert result.exit_code == 0, result.output
    assert len(pd.read_csv(target)) == 200


# ---- sample data --------------------------------------------------------------------

def test_sample_is_the_same_every_time_and_clearly_fictional():
    first, second = generate_sample(), generate_sample()
    assert first.equals(second)
    assert len(first) == 200
    emails = first["email"].dropna().astype(str).str.strip().str.lower()
    domains = {e.split("@")[-1] for e in emails if "@" in e}
    domains = {d for d in domains if "." in d}                # some sample addresses are broken on purpose
    assert domains and all(d.endswith(".example") or d == "mailinator.com" for d in domains), domains
    websites = first["website"].dropna().astype(str).str.lower()
    assert websites.str.contains(".example", regex=False).all()


def test_sample_has_the_mess_the_readme_promises():
    df = load_sample()
    emails = df["email"].astype("string").str.strip().str.lower()
    assert emails.dropna().duplicated().sum() >= 5           # the same address more than once
    assert df["email"].isna().sum() >= 1                     # missing emails
    assert df["title"].nunique() > 20                        # job titles written many ways


def test_bundled_sample_file_matches_its_generator(repo_root):
    from engine.sample import SAMPLE_AS_OF, SAMPLE_PATH
    assert is_bundled_sample(repo_root / "data" / "sample_leads.csv")
    on_disk = SAMPLE_PATH.read_text(encoding="utf-8").splitlines()
    generated = generate_sample(as_of=SAMPLE_AS_OF).to_csv(index=False).splitlines()
    assert on_disk == generated, "data/sample_leads.csv is out of date: run python scripts/generate_sample.py"


# ---- MCP server ---------------------------------------------------------------------

def rpc(method, params=None, request_id=1):
    return mcp_server.handle_message({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params or {}})


def call(name, arguments):
    result = rpc("tools/call", {"name": name, "arguments": arguments})["result"]
    text = result["content"][0]["text"]
    return bool(result.get("isError")), (text if result.get("isError") else json.loads(text))


def test_mcp_handshake_and_tool_list():
    init = rpc("initialize")["result"]
    assert init["serverInfo"]["name"] == "ai-data-governance-engine"
    tools = {tool["name"]: tool for tool in rpc("tools/list")["result"]["tools"]}
    assert set(tools) == {"validate_email", "normalize_record", "score_lead", "check_duplicate",
                          "detect_pii", "enrich_company", "health_score", "check_suppression"}
    for tool in tools.values():
        assert tool["description"] and tool["inputSchema"]["type"] == "object"


def test_mcp_protocol_errors():
    assert rpc("nope")["error"]["code"] == -32601
    assert mcp_server.handle_message("garbage")["error"]["code"] == -32600
    assert mcp_server.handle_message({"id": 1})["error"]["code"] == -32600
    assert mcp_server.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    assert rpc("ping")["result"] == {}


def test_mcp_tool_errors_are_answers_not_crashes():
    is_error, text = call("validate_email", {})
    assert is_error and "missing required argument" in text
    is_error, text = call("nope", {})
    assert is_error and "Unknown tool" in text


def test_mcp_normalize_record():
    is_error, record = call("normalize_record", {"email": " A@X.example ", "first_name": "ASHA", "title": "vp sales",
                                                 "country": "uk", "phone": "020 7946 0958", "company": "X Co Ltd."})
    assert not is_error
    assert record["email_normalized"] == "a@x.example"
    assert record["first_name"] == "Asha"
    assert record["title_standardized"] == "Vice President of Sales"
    assert record["country"] == "United Kingdom"
    assert record["phone_e164"] == "+442079460958"
    assert record["company_clean"] == "X Co"


def test_mcp_duplicate_check_is_honest_about_what_it_compared():
    # Regression: this tool used to answer "not a duplicate" for everything.
    lead = {"email": "A@x.example", "first_name": "Asha", "last_name": "Verma"}
    _, nothing = call("check_duplicate", lead)
    assert nothing["checked"] is False and nothing["is_potential_duplicate"] is None

    reference = [{"email": "a@x.example", "first_name": "Asha", "last_name": "Verma"},
                 {"email": "b@x.example", "first_name": "Ben", "last_name": "Okafor"}]
    _, found = call("check_duplicate", {**lead, "reference_records": reference})
    assert found["checked"] is True and found["is_potential_duplicate"] is True
    assert found["reference_records_compared"] == 2

    _, clear = call("check_duplicate", {"email": "zed@x.example", "first_name": "Zed", "last_name": "Quill",
                                        "reference_records": reference})
    assert clear["checked"] is True and clear["is_potential_duplicate"] is False


def test_mcp_suppression_check_is_honest_about_what_it_compared(tmp_path, monkeypatch):
    # Regression: this tool used to answer "not suppressed" for everything.
    monkeypatch.delenv("FORGE_SUPPRESSION_FILE", raising=False)
    _, nothing = call("check_suppression", {"email": "a@x.example"})
    assert nothing["checked"] is False and nothing["is_suppressed"] is None

    _, listed = call("check_suppression", {"email": "a@x.example", "suppression_list": ["A@X.example"]})
    assert listed["is_suppressed"] is True
    _, by_domain = call("check_suppression", {"email": "a@x.example", "suppression_list": ["x.example"]})
    assert by_domain["is_suppressed"] is True
    _, clear = call("check_suppression", {"email": "a@x.example", "suppression_list": ["other@y.example"]})
    assert clear["checked"] is True and clear["is_suppressed"] is False

    path = tmp_path / "suppress.txt"
    path.write_text("# do not contact\na@x.example\n", encoding="utf-8")
    monkeypatch.setenv("FORGE_SUPPRESSION_FILE", str(path))
    _, from_file = call("check_suppression", {"email": "A@x.example"})
    assert from_file["is_suppressed"] is True


def test_mcp_pii_risk_follows_the_most_sensitive_field():
    _, report = call("detect_pii", {"record": {"email": "a@x.example", "ssn": "123-45-6789"}})
    assert report["risk_level"] == "high"
    assert {"email", "ssn"} <= {field["column"] for field in report["pii_fields_detected"]}
    _, mild = call("detect_pii", {"record": {"favourite_colour": "green"}})
    assert mild["risk_level"] == "none" and mild["pii_count"] == 0


def test_mcp_health_score_and_enrichment_offline():
    _, health = call("health_score", {"records": [{"email": "a@x.example", "first_name": "A"}]})
    assert health["completeness"] == 100.0 and health["validity"] is None
    _, company = call("enrich_company", {"domain": "x.example"})
    assert company["status"] == "reserved"


def test_mcp_answers_are_plain_json():
    for name, arguments in (("validate_email", {"email": "info@x.example"}),
                            ("score_lead", {"email": "a@x.example", "title": "VP Sales"})):
        is_error, _ = call(name, arguments)
        assert not is_error


# ---- DNS helper ---------------------------------------------------------------------

def test_dns_failure_is_reported_as_unavailable_not_as_no_record():
    with pytest.raises(dnsutil.DNSUnavailable):
        dnsutil.resolve("a-real-looking-domain.com", "MX")


@pytest.mark.skipif(not dnsutil.HAS_DNS, reason="dnspython is not installed")
def test_dns_resolver_gives_each_server_a_short_turn(monkeypatch):
    import dns.resolver

    class Fake:
        def __init__(self):
            self.nameservers = ["192.0.2.1", "0.0.0.0", "192.0.2.2"]
            self.timeout = 30
            self.lifetime = 30

    monkeypatch.setattr(dns.resolver, "Resolver", Fake)
    monkeypatch.setattr(dnsutil, "_preferred", "192.0.2.2")
    resolver = dnsutil._resolver()
    assert resolver.nameservers == ["192.0.2.2", "192.0.2.1"]     # unusable entry dropped, last good one first
    assert resolver.timeout == dnsutil.PER_SERVER_SECONDS
    assert resolver.lifetime == dnsutil.LOOKUP_SECONDS
    assert dnsutil.PER_SERVER_SECONDS * 2 < dnsutil.LOOKUP_SECONDS   # one dead server cannot use up a lookup
