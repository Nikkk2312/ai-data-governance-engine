"""End to end on a hand-made list where every right answer is known in advance.

tests/fixtures/handmade_leads.csv holds 13 rows:

* rows 1 to 3   Asha Verma three times: same email in different case, one with a +tag
* rows 4 and 5  Ben / Benn Okafor: different emails, same phone
* rows 6 to 10  five different people, with a missing email, a role mailbox,
                a throwaway address, an address that is not an email, blank cells
* rows 11 to 13 Hana Kim, Ivan Petrov, Hanna Kim: colleagues with similar names,
                different emails and different phones

Expected: Asha's three rows become one, Ben's two become one, Hana and Hanna
wait in the review queue, everyone else is untouched. 13 rows in, 10 out.
"""

import pandas as pd
import pytest

from engine.audit import AuditLog
from engine.compliance import apply_compliance
from engine.config import load_config
from engine.dedupe import deduplicate
from engine.enrich import enrich_dataframe
from engine.health import compute_health_score
from engine.icp import score_icp_dataframe
from engine.ingest import load_file
from engine.llm import classify_titles_batch
from engine.normalize import normalize_dataframe
from engine.phone import normalize_phones_in_dataframe
from engine.scoring import score_dataset
from engine.validate import validate_dataframe


@pytest.fixture(scope="module")
def run(handmade_csv):
    config = load_config()
    audit = AuditLog()
    raw = load_file(handmade_csv)
    df = normalize_dataframe(raw.copy(), config)
    df = normalize_phones_in_dataframe(df, audit)
    df, dedupe_stats = deduplicate(df, config, audit=audit)
    df = validate_dataframe(df, audit)
    df = enrich_dataframe(df, audit)
    df = classify_titles_batch(df)
    df = score_dataset(df, config)
    df, compliance = apply_compliance(df)
    df = score_icp_dataframe(df, config.get("icp"))
    health = compute_health_score(df, compliance_report=compliance)
    return {"raw": raw, "df": df.reset_index(drop=True), "dedupe": dedupe_stats,
            "compliance": compliance, "health": health, "audit": audit}


def person(df, first, last):
    rows = df[(df["first_name"] == first) & (df["last_name"] == last)]
    assert len(rows) == 1, f"expected exactly one {first} {last}, found {len(rows)}"
    return rows.iloc[0]


def test_thirteen_rows_in_ten_out(run):
    assert len(run["raw"]) == 13
    assert len(run["df"]) == 10
    stats = run["dedupe"]
    assert stats["records_before"] == 13
    assert stats["records_after"] == 10
    assert stats["records_merged"] == 3
    assert stats["exact_duplicate_clusters"] == 1
    assert stats["fuzzy_auto_merged"] == 1
    assert stats["fuzzy_sent_to_review"] == 1


def test_no_person_is_lost_and_none_is_invented(run):
    people = sorted(zip(run["df"]["first_name"], run["df"]["last_name"]))
    assert people == sorted([
        ("Asha", "Verma"), ("Ben", "Okafor"), ("Carla", "Diaz"), ("Dev", "Patel"), ("Eve", "Stone"),
        ("Finn", "Lee"), ("Gia", "Rossi"), ("Hana", "Kim"), ("Hanna", "Kim"), ("Ivan", "Petrov"),
    ])
    assert int(pd.to_numeric(run["df"]["merged_records"]).sum()) == 13     # every input row is accounted for


def test_asha_is_one_record_holding_the_best_of_three(run):
    asha = person(run["df"], "Asha", "Verma")
    assert int(asha["merged_records"]) == 3
    assert asha["email_normalized"] == "asha.verma@northwind-demo.example"
    assert asha["phone_e164"] == "+14155550101"
    assert asha["title_standardized"] == "Vice President of Sales"
    assert asha["country"] == "United States"
    assert asha["industry"] == "Software"
    assert asha["city"] == "San Francisco"


def test_ben_keeps_both_addresses(run):
    ben = person(run["df"], "Ben", "Okafor")
    assert int(ben["merged_records"]) == 2
    assert ben["email_normalized"] == "ben.okafor@northwind-demo.example"
    assert "b.okafor@northwind-demo.example" in str(ben["alt_emails"])
    assert ben["title_standardized"] == "Senior Marketing Manager"


def test_hana_and_hanna_wait_for_a_person_to_decide(run):
    queue = run["dedupe"]["review_queue"]
    assert len(queue) == 1
    names = {queue[0]["record_a"]["first_name"], queue[0]["record_b"]["first_name"]}
    assert names == {"Hana", "Hanna"}
    assert 75 <= queue[0]["similarity"] <= 100
    assert int(person(run["df"], "Hana", "Kim")["merged_records"]) == 1
    assert int(person(run["df"], "Hanna", "Kim")["merged_records"]) == 1


@pytest.mark.parametrize("first, last, title, seniority, function", [
    ("Asha", "Verma", "Vice President of Sales", "vp", "sales"),
    ("Ben", "Okafor", "Senior Marketing Manager", "manager", "marketing"),
    ("Carla", "Diaz", "Chief Executive Officer", "c-level", "executive"),
    ("Dev", "Patel", "Director of Engineering", "director", "engineering"),
    ("Eve", "Stone", "Marketing Coordinator", "junior", "marketing"),
    ("Finn", "Lee", "Sales Representative", "mid", "sales"),
    ("Gia", "Rossi", "Chief Marketing Officer", "c-level", "executive"),
    ("Ivan", "Petrov", "Account Executive", "mid", "sales"),
])
def test_job_titles_are_standardised_and_classified(run, first, last, title, seniority, function):
    row = person(run["df"], first, last)
    assert row["title_standardized"] == title
    assert row["seniority"] == seniority
    assert row["job_function"] == function


@pytest.mark.parametrize("first, last, country", [
    ("Asha", "Verma", "United States"), ("Carla", "Diaz", "United Kingdom"), ("Dev", "Patel", "United Kingdom"),
    ("Eve", "Stone", "Germany"), ("Finn", "Lee", "United States"), ("Gia", "Rossi", "Italy"),
])
def test_countries_come_out_one_way(run, first, last, country):
    assert person(run["df"], first, last)["country"] == country


@pytest.mark.parametrize("first, last, e164", [
    ("Asha", "Verma", "+14155550101"), ("Carla", "Diaz", "+442079460958"),
    ("Finn", "Lee", "+15125550199"), ("Gia", "Rossi", "+390655550100"),
])
def test_phones_come_out_in_e164(run, first, last, e164):
    row = person(run["df"], first, last)
    assert row["phone_e164"] == e164
    assert str(row["phone_valid"]) == "True"


def test_blank_phones_stay_blank(run):
    for first, last in (("Dev", "Patel"), ("Eve", "Stone")):
        assert not isinstance(person(run["df"], first, last)["phone_e164"], str)


@pytest.mark.parametrize("first, last, category", [
    ("Asha", "Verma", "unknown"), ("Dev", "Patel", "missing"), ("Eve", "Stone", "role-based"),
    ("Finn", "Lee", "disposable"), ("Gia", "Rossi", "invalid"),
])
def test_email_categories(run, first, last, category):
    assert person(run["df"], first, last)["email_category"] == category


def test_missing_values_are_left_missing(run):
    dev = person(run["df"], "Dev", "Patel")
    assert pd.isna(dev["email"]) and pd.isna(dev["website"]) and pd.isna(dev["industry"])
    gia = person(run["df"], "Gia", "Rossi")
    assert gia["email"] == "not-an-email"            # a bad value is flagged, never rewritten or dropped


def test_original_columns_survive(run):
    for column in run["raw"].columns:
        assert column in run["df"].columns


def test_scores_follow_the_rubric(run):
    df = run["df"]
    weights = load_config()["scoring"]["rubric"]
    for _, row in df.iterrows():
        expected = sum(float(row[name]) * weights[name]["weight"]
                       for name in ("completeness", "consistency", "connectedness", "currentness"))
        assert float(row["composite"]) == pytest.approx(expected, abs=0.001)
        tier = "AI-Ready" if row["composite"] >= 0.80 else "Needs Work" if row["composite"] >= 0.50 else "Not AI-Ready"
        assert row["tier"] == tier
    dev = person(df, "Dev", "Patel")
    asha = person(df, "Asha", "Verma")
    assert float(dev["completeness"]) < float(asha["completeness"]) == 1.0
    assert "missing email" in dev["score_reasons"]
    assert float(person(df, "Gia", "Rossi")["consistency"]) < 1.0
    assert "not a valid address" in person(df, "Gia", "Rossi")["score_reasons"]


def test_compliance_flags_follow_the_country(run):
    df = run["df"]
    flagged = {(r["first_name"], bool(r["gdpr_flag"])) for _, r in df.iterrows()}
    assert ("Carla", True) in flagged and ("Eve", True) in flagged and ("Gia", True) in flagged
    assert ("Finn", False) in flagged and ("Ivan", False) in flagged
    assert run["compliance"]["gdpr_records"] == 4
    assert bool(person(df, "Asha", "Verma")["ccpa_flag"]) is True        # San Francisco


def test_health_is_measured_on_every_part(run):
    health = run["health"]
    assert health["not_measured"] == {}
    assert health["uniqueness"] == 100.0
    assert 0 < health["overall"] <= 100
    assert health["grade"] in {"A", "B", "C", "D", "F"}


def test_every_change_is_in_the_audit_log(run):
    summary = run["audit"].summary
    assert summary["total_changes"] > 0
    assert {"normalize", "validate"} <= set(summary["by_type"])


def test_running_the_whole_pipeline_a_second_time_changes_no_record_count(run):
    config = load_config()
    df = run["df"].copy()
    before_columns = list(df.columns)
    df = normalize_dataframe(df, config)
    df = normalize_phones_in_dataframe(df)
    df, stats = deduplicate(df, config, audit=AuditLog())
    df = validate_dataframe(df, AuditLog())
    df = enrich_dataframe(df, AuditLog())
    df = classify_titles_batch(df)
    df = score_dataset(df, config)
    df, _ = apply_compliance(df)
    df = score_icp_dataframe(df, config.get("icp"))
    assert len(df) == 10
    assert stats["records_merged"] == 0
    # Regression: a second run used to treat the engine's own columns as raw input and
    # add columns such as "icp_domain_presence_canonical".
    assert sorted(df.columns) == sorted(before_columns)
    first = run["df"]
    for column in ("email_normalized", "title_standardized", "phone_e164", "country", "tier", "icp_tier"):
        assert df[column].astype(str).tolist() == first[column].astype(str).tolist(), column
