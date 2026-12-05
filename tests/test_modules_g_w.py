"""Regression tests for the engine modules whose names start with g to w.

Every test covers one audited bug. All data is made up: people, companies and
domains here do not exist.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest


def _people() -> pd.DataFrame:
    return pd.DataFrame({
        "first_name": ["Asha", "Ben", "Chen", "Dara"],
        "last_name": ["Verma", "Okoro", "Li", "Novak"],
        "email": ["asha.verma@northwind.example", "ben.okoro@northwind.example",
                  "chen.li@harbor.example", "dara.novak@harbor.example"],
        "company": ["Northwind Demo", "Northwind Demo", "Harbor Sample Co", "Harbor Sample Co"],
        "title": ["Marketing Specialist", "Director of Sales", "Data Analyst", "Chief Executive Officer"],
    })


# ---------------------------------------------------------------------------
# nlq
# ---------------------------------------------------------------------------

def test_nlq_health_score_query_does_not_raise_keyerror():
    from engine.nlq import execute_query

    result = execute_query("What is the health score?", _people())
    assert result["type"] == "answer", result
    assert "Health Score" in result["answer"]


def test_nlq_count_with_filter_is_not_the_total_row_count():
    from engine.nlq import execute_query

    df = _people()
    df["email_category"] = ["valid", "invalid", "valid", "risky"]
    result = execute_query("How many records with email_category is valid?", df)
    assert result["type"] == "answer", result
    assert result["value"] == 2


def test_nlq_plain_count_still_counts_all_rows():
    from engine.nlq import execute_query

    assert execute_query("How many records?", _people())["value"] == 4
    assert execute_query("how many contacts are there", _people())["value"] == 4


def test_nlq_find_stale_records_uses_the_stale_flag():
    from engine.nlq import execute_query

    df = _people()
    df["is_stale"] = [True, False, False, True]
    result = execute_query("Find stale records", df)
    assert result["type"] == "table", result
    assert result["count"] == 2


def test_nlq_contains_is_not_read_as_equality():
    from engine.nlq import execute_query

    result = execute_query("show records where title contains specialist", _people())
    assert result["type"] == "table", result
    assert result["count"] == 1
    assert result["data"][0]["first_name"] == "Asha"


def test_nlq_every_suggested_query_runs():
    from engine.nlq import execute_query, get_query_suggestions

    df = _people()
    df["email_category"] = ["valid", "invalid", "valid", "risky"]
    df["is_stale"] = [True, False, False, True]
    df["icp_score"] = [0.9, 0.4, 0.2, 0.7]
    df["industry"] = ["Software", "Software", "Retail", "Retail"]
    for query in get_query_suggestions(df):
        result = execute_query(query, df)
        assert result["type"] != "error", (query, result)


def test_nlq_average_of_empty_column_is_not_nan():
    from engine.nlq import execute_query

    df = _people()
    df["deal_value"] = np.nan
    result = execute_query("average of deal_value", df)
    json.dumps(result, allow_nan=False)


# ---------------------------------------------------------------------------
# next_best_action
# ---------------------------------------------------------------------------

def test_next_best_action_empty_lead_gets_no_demo_follow_up():
    from engine.next_best_action import NextBestActionEngine

    engine = NextBestActionEngine()
    assert engine.recommend({}) == []


def test_next_best_action_demo_follow_up_needs_a_demo():
    from engine.next_best_action import NextBestActionEngine

    engine = NextBestActionEngine()
    ids = [r["rule_id"] for r in engine.recommend({"last_action": "demo", "days_since_action": 3})]
    assert ids == ["demo_follow_up"]
    assert engine.recommend({"last_action": "email", "days_since_action": 3}) == []
    assert engine.recommend({"last_action": "demo", "days_since_action": 1}) == []


def test_next_best_action_closed_lost_needs_enough_days():
    from engine.next_best_action import NextBestActionEngine

    engine = NextBestActionEngine()
    early = [r["rule_id"] for r in engine.recommend({"stage": "closed_lost", "days_since_close": 10})]
    late = [r["rule_id"] for r in engine.recommend({"stage": "closed_lost", "days_since_close": 120})]
    assert "re_engage_lost" not in early
    assert "re_engage_lost" in late


def test_next_best_action_old_signal_is_not_recent():
    from engine.next_best_action import NextBestActionEngine

    engine = NextBestActionEngine()
    engine.add_custom_rule("webinar_follow_up", {"signal": "webinar_attended", "recency_hours": 24},
                           "Send the webinar notes")
    old = datetime.now() - timedelta(days=5)
    fresh = datetime.now() - timedelta(hours=2)
    stale = engine.recommend({"signals": [{"type": "webinar_attended", "timestamp": old.isoformat()}]})
    recent = engine.recommend({"signals": [{"type": "webinar_attended", "timestamp": fresh.isoformat()}]})
    assert [r["rule_id"] for r in stale] == []
    assert [r["rule_id"] for r in recent] == ["webinar_follow_up"]


def test_next_best_action_unknown_condition_key_never_matches():
    from engine.next_best_action import NextBestActionEngine

    engine = NextBestActionEngine()
    engine.add_custom_rule("typo_rule", {"scor_min": 10}, "Do something")
    assert engine.recommend({"score": 99, "stage": "none"}) == []


def test_next_best_action_accepts_long_lifecycle_stage_labels():
    from engine.next_best_action import NextBestActionEngine

    engine = NextBestActionEngine()
    hot = [r["rule_id"] for r in engine.recommend({"score": 90, "lifecycle_stage": "marketing_qualified"})]
    cold = [r["rule_id"] for r in engine.recommend({"days_inactive": 45, "stage": "Sales Qualified"})]
    assert "hot_lead_call" in hot
    assert "stale_lead_nurture" in cold


def test_next_best_action_none_score_and_stage_do_not_crash():
    from engine.next_best_action import NextBestActionEngine

    engine = NextBestActionEngine()
    assert engine.recommend({"score": None, "stage": None, "signals": None,
                             "days_inactive": None, "account_contacts": None}) == []


# ---------------------------------------------------------------------------
# workflow_automation
# ---------------------------------------------------------------------------

def test_workflow_auto_qualify_does_not_demote_a_customer():
    from engine.workflow_automation import WorkflowEngine

    df = _people()
    df["lifecycle_stage"] = ["customer", "lead", "opportunity", None]
    out, _ = WorkflowEngine().run_workflows(df)
    assert list(out["lifecycle_stage"]) == ["customer", "marketing_qualified", "opportunity", "marketing_qualified"]


def test_workflow_high_score_alert_fires_on_fraction_icp_score():
    from engine.workflow_automation import WorkflowEngine

    df = _people()
    df["icp_score"] = [0.92, 0.3, 0.81, None]
    out, report = WorkflowEngine().run_workflows(df)
    assert report["by_workflow"].get("high_score_alert") == 2
    assert list(out["priority"].fillna("")) == ["high", "", "high", ""]


def test_workflow_tag_and_alert_actions_reach_the_dataframe():
    from engine.workflow_automation import WorkflowEngine

    engine = WorkflowEngine()
    for w in engine.workflows:
        w.enabled = False
    engine.create_workflow(
        "flag_harbor",
        triggers=[{"type": "field_value", "field": "company", "operator": "contains", "value": "harbor"}],
        actions=[{"type": "tag", "params": {"tag": "harbor_account"}},
                 {"type": "alert", "params": {"message": "Check this account"}}],
    )
    out, report = engine.run_workflows(_people())
    assert report["by_workflow"] == {"flag_harbor": 2}
    tag_col = [c for c in out.columns if "tag" in c.lower()]
    alert_col = [c for c in out.columns if "alert" in c.lower()]
    assert tag_col and alert_col
    assert "harbor_account" in str(out[tag_col[0]].iloc[2])
    assert out[alert_col[0]].iloc[3] == "Check this account"
    assert not pd.notna(out[tag_col[0]].iloc[0])


def test_workflow_score_boost_leaves_deliverability_score_alone():
    from engine.workflow_automation import WorkflowAction

    record = {"deliverability_score": 0.95, "lead_score": 40}
    WorkflowAction("score_boost", {"boost": 10}).execute(record)
    assert record["deliverability_score"] == 0.95
    assert record["lead_score"] == 50

    only_deliverability = {"deliverability_score": 0.95}
    WorkflowAction("score_boost", {"boost": 10}).execute(only_deliverability)
    assert only_deliverability == {"deliverability_score": 0.95}


def test_workflow_to_dict_round_trips_through_create_workflow():
    from engine.workflow_automation import WorkflowEngine

    engine = WorkflowEngine()
    saved = engine.workflows[0].to_dict()
    clone = engine.create_workflow("copy", "", saved["triggers"], saved["actions"])
    assert clone.triggers[0].trigger_type == "score_threshold"
    assert clone.triggers[0].threshold == 80
    assert clone.actions[0].action_type == "tag"
    assert clone.actions[0].params == {"tag": "high_priority"}


def test_workflow_score_threshold_supports_every_operator():
    from engine.workflow_automation import WorkflowTrigger

    record = {"lead_score": 50}
    assert WorkflowTrigger("score_threshold", field="lead_score", operator="==", threshold=50).evaluate(record)
    assert WorkflowTrigger("score_threshold", field="lead_score", operator="<", threshold=60).evaluate(record)
    assert WorkflowTrigger("score_threshold", field="lead_score", operator="!=", threshold=10).evaluate(record)
    assert not WorkflowTrigger("score_threshold", field="lead_score", operator="<", threshold=50).evaluate(record)
    assert not WorkflowTrigger("score_threshold", field="lead_score", operator="!=", threshold=50).evaluate(record)
    assert not WorkflowTrigger("score_threshold", field="lead_score", operator=">=", threshold=10).evaluate(
        {"lead_score": float("nan")})


def test_workflow_missing_value_does_not_pass_not_equal():
    from engine.workflow_automation import WorkflowTrigger

    trigger = WorkflowTrigger("field_value", field="country", operator="!=", value="US")
    assert trigger.evaluate({"country": "DE"})
    assert not trigger.evaluate({"country": float("nan")})
    assert not trigger.evaluate({})


def test_workflow_run_keeps_a_non_default_index():
    from engine.workflow_automation import WorkflowEngine

    df = _people()
    df.index = ["a", "b", "c", "d"]
    df["icp_score"] = [0.92, 0.3, 0.81, 0.1]
    out, _ = WorkflowEngine().run_workflows(df)
    assert list(out.index) == ["a", "b", "c", "d"]
    assert len(out) == 4


# ---------------------------------------------------------------------------
# waterfall
# ---------------------------------------------------------------------------

def _industry_provider(name="demo_source", cost=0.5):
    from engine.waterfall import EnrichmentProvider

    return EnrichmentProvider(name, lambda record: {"industry": "Software"}, ["industry", "employee_count"],
                              cost_per_record=cost)


def test_waterfall_fills_a_nan_cell_in_an_existing_column():
    from engine.waterfall import WaterfallEngine

    engine = WaterfallEngine()
    engine.add_provider(_industry_provider())
    df = pd.DataFrame({"domain": ["northwind.example", "harbor.example"], "industry": [np.nan, "Retail"]})
    out, summary = engine.enrich_dataframe(df, target_fields=["industry"])
    assert list(out["industry"]) == ["Software", "Retail"]
    assert summary["total_fields_filled"] == 1


def test_waterfall_max_records_keeps_every_row_and_the_index():
    from engine.waterfall import WaterfallEngine

    engine = WaterfallEngine()
    engine.add_provider(_industry_provider())
    df = pd.DataFrame({"domain": [f"site{i}.example" for i in range(20)], "industry": [None] * 20},
                      index=range(100, 120))
    out, summary = engine.enrich_dataframe(df, target_fields=["industry"], max_records=5)
    assert len(out) == 20
    assert list(out.index) == list(range(100, 120))
    assert summary["records_processed"] == 5
    assert out["industry"].notna().sum() == 5
    assert out["domain"].iloc[19] == "site19.example"


def test_waterfall_cost_totals_agree():
    from engine.waterfall import WaterfallEngine

    engine = WaterfallEngine()
    engine.add_provider(_industry_provider(cost=0.5))
    df = pd.DataFrame({"domain": ["northwind.example", "harbor.example"]})
    _, summary = engine.enrich_dataframe(df, target_fields=["industry", "employee_count"])
    provider_total = sum(p["total_cost"] for p in engine.get_provider_stats())
    assert summary["total_cost"] == provider_total == 1.0
    # one call per record, not one per missing field
    assert engine.get_provider_stats()[0]["calls"] == 2


def test_waterfall_default_providers_say_they_are_not_configured():
    from engine.waterfall import create_default_waterfall

    engine = create_default_waterfall()
    df = pd.DataFrame({"domain": ["northwind.example"], "industry": [None]})
    out, summary = engine.enrich_dataframe(df)
    assert len(out) == 1
    assert summary["total_fields_filled"] == 0
    assert summary["simulated"] is True
    assert "no provider configured" in summary["note"].lower()
    assert all(p["status"] == "not_configured" for p in engine.get_provider_stats())


def test_waterfall_rate_limit_is_enforced():
    from engine.waterfall import EnrichmentProvider

    provider = EnrichmentProvider("limited", lambda record: {"industry": "Software"}, ["industry"], rate_limit=2)
    results = [provider.enrich({}) for _ in range(4)]
    assert results[:2] == [{"industry": "Software"}] * 2
    assert results[2:] == [None, None]
    assert provider.stats["rate_limited"] == 2


# ---------------------------------------------------------------------------
# lifecycle
# ---------------------------------------------------------------------------

def test_lifecycle_fraction_icp_score_reaches_qualified_stages():
    from engine.lifecycle import LifecycleManager

    df = _people()
    df["icp_score"] = [0.9, 0.65, 0.35, 0.1]
    out = LifecycleManager().assign_stages(df)
    assert list(out["lifecycle_stage"]) == ["sales_qualified", "marketing_qualified", "lead", "subscriber"]


def test_lifecycle_advance_without_a_score_does_not_promote_everyone():
    from engine.lifecycle import LifecycleManager

    manager = LifecycleManager()
    df = _people()
    for _ in range(4):
        df, report = manager.advance_stages(df)
    assert set(df["lifecycle_stage"]) == {"subscriber"}
    assert report["total_transitions"] == 0


def test_lifecycle_nan_score_does_not_pass_the_minimum():
    from engine.lifecycle import LifecycleManager

    df = _people()
    df["lifecycle_stage"] = ["lead"] * 4
    df["icp_score"] = [0.9, np.nan, 0.2, np.nan]
    out, report = LifecycleManager().advance_stages(df)
    assert list(out["lifecycle_stage"]) == ["marketing_qualified", "lead", "lead", "lead"]
    assert report["total_transitions"] == 1


def test_lifecycle_status_text_is_matched_as_whole_words():
    from engine.lifecycle import LifecycleManager

    df = _people()
    df["lead_status"] = ["Marketing Qualified Lead", "Dropped", "Closed Won", "SQL"]
    out = LifecycleManager().assign_stages(df)
    assert list(out["lifecycle_stage"]) == ["marketing_qualified", "subscriber", "customer", "sales_qualified"]


def test_lifecycle_churned_is_not_counted_as_evangelist():
    from engine.lifecycle import LifecycleManager

    df = pd.DataFrame({"lifecycle_stage": ["customer", "customer", "churned", "churned", "lead"]})
    funnel = LifecycleManager().get_funnel(df)
    assert funnel["conversion_rates"]["customer_to_evangelist"] == 0.0
    assert funnel["conversion_rates"]["opportunity_to_customer"] == 1.0


def test_lifecycle_advance_works_on_a_text_index():
    from engine.lifecycle import LifecycleManager

    df = _people()
    df.index = ["r1", "r2", "r3", "r4"]
    df["lifecycle_stage"] = ["lead"] * 4
    df["icp_score"] = [0.9, 0.9, 0.1, 0.1]
    out, report = LifecycleManager().advance_stages(df)
    assert report["total_transitions"] == 2
    assert list(out.index) == ["r1", "r2", "r3", "r4"]
    assert out.loc["r1", "lifecycle_stage"] == "marketing_qualified"


# ---------------------------------------------------------------------------
# import_cleanse
# ---------------------------------------------------------------------------

def test_import_cleanse_row_with_empty_leading_cells_is_not_dropped_as_header():
    from engine.import_cleanse import ImportCleanser

    df = pd.DataFrame({
        "a": ["x", np.nan, "z"],
        "b": ["x", np.nan, "z"],
        "c": ["x", np.nan, "z"],
        "d": ["one@northwind.example", "two@northwind.example", "three@northwind.example"],
    })
    out, report = ImportCleanser().cleanse(df)
    assert len(out) == 3
    assert "two@northwind.example" in set(out["d"])
    assert not any(r["rule"] == "remove_repeated_headers" for r in report["rules_applied"])


def test_import_cleanse_still_removes_a_real_repeated_header_row():
    from engine.import_cleanse import ImportCleanser

    df = pd.DataFrame({
        "First Name": ["Asha", "First Name", "Ben"],
        "Last Name": ["Verma", "Last Name", "Okoro"],
        "Email": ["asha.verma@northwind.example", "Email", "ben.okoro@northwind.example"],
    })
    out, _ = ImportCleanser().cleanse(df)
    assert list(out["first_name"]) == ["Asha", "Ben"]


def test_import_cleanse_keeps_country_code_na():
    from engine.import_cleanse import ImportCleanser

    df = pd.DataFrame({"company": ["Northwind Demo", "Harbor Sample Co"], "country": ["NA", "DE"],
                       "notes": ["NA", "called once"]})
    out, _ = ImportCleanser().cleanse(df)
    assert list(out["country"]) == ["NA", "DE"]
    assert pd.isna(out["notes"].iloc[0])


def test_import_cleanse_does_not_count_empty_cells_as_fixed():
    from engine.import_cleanse import ImportCleanser

    df = pd.DataFrame({"name": ["Al", None], "city": ["Pune", "Goa"]})
    _, report = ImportCleanser().cleanse(df)
    assert report["total_issues_fixed"] == 0
    assert report["rules_applied"] == []


def test_import_cleanse_counts_real_whitespace_fixes():
    from engine.import_cleanse import ImportCleanser

    df = pd.DataFrame({"name": ["  Asha  ", None, "Ben"], "city": ["Pune", "Goa", "Agra"]})
    out, report = ImportCleanser().cleanse(df)
    assert out["name"].iloc[0] == "Asha"
    assert {"rule": "strip_whitespace", "fixed": 1} in report["rules_applied"]


def test_import_cleanse_columns_that_differ_only_by_case_do_not_crash():
    from engine.import_cleanse import ImportCleanser

    df = pd.DataFrame({
        "Email": ["asha.verma@northwind.example", "ben.okoro@northwind.example"],
        "EMAIL": ["asha@harbor.example", "ben@harbor.example"],
        "Name": ["Asha", "Ben"],
    })
    out, _ = ImportCleanser().cleanse(df)
    assert len(out) == 2
    assert len(set(out.columns)) == len(out.columns)
    values = {v for col in out.columns for v in out[col]}
    assert "asha@harbor.example" in values and "asha.verma@northwind.example" in values


# ---------------------------------------------------------------------------
# ownership_transfer
# ---------------------------------------------------------------------------

def _owned() -> pd.DataFrame:
    df = _people()
    df["owner"] = ["rep_a", "rep_a", "rep_b", "rep_b"]
    df["region"] = ["EMEA", "APAC", "EMEA", None]
    return df


def test_ownership_transfer_missing_criteria_column_moves_nobody():
    from engine.ownership_transfer import OwnershipManager

    df = _owned().drop(columns=["region"])
    out, report = OwnershipManager().transfer_by_criteria(df, {"region": "EMEA"}, "rep_z")
    assert report["transferred"] == 0
    assert "error" in report
    assert list(out["owner"]) == ["rep_a", "rep_a", "rep_b", "rep_b"]


def test_ownership_transfer_empty_criteria_moves_nobody():
    from engine.ownership_transfer import OwnershipManager

    out, report = OwnershipManager().transfer_by_criteria(_owned(), {}, "rep_z")
    assert report["transferred"] == 0
    assert "error" in report
    assert "rep_z" not in set(out["owner"])


def test_ownership_transfer_matching_criteria_still_moves_records():
    from engine.ownership_transfer import OwnershipManager

    out, report = OwnershipManager().transfer_by_criteria(_owned(), {"region": "emea"}, "rep_z")
    assert report["transferred"] == 2
    assert list(out["owner"]) == ["rep_z", "rep_a", "rep_z", "rep_b"]


def test_ownership_round_robin_with_no_owners_does_not_divide_by_zero():
    from engine.ownership_transfer import OwnershipManager

    out, report = OwnershipManager().round_robin_assign(_people(), [])
    assert report["assigned"] == 0
    assert "error" in report
    assert len(out) == 4


# ---------------------------------------------------------------------------
# retention
# ---------------------------------------------------------------------------

def _aged() -> pd.DataFrame:
    df = _people()
    df["last_updated"] = ["2019-01-01", "2019-01-01", "2019-01-01", "2099-01-01"]
    df["email_category"] = ["valid", "valid", "invalid", "valid"]
    df["company_name"] = df["company"]
    df["phone"] = ["+1 415 555 0101", "+1 415 555 0102", "+1 415 555 0103", "+1 415 555 0104"]
    df["phone_valid"] = [True, True, False, True]
    df["linkedin_url"] = ["https://www.linkedin.example/in/asha-verma"] * 4
    return df


def test_retention_missing_condition_column_does_not_delete_everything():
    from engine.retention import RetentionManager

    manager = RetentionManager()
    manager.add_policy("drop_bounced", "last_updated", 30, "delete", condition={"bounce_status": "hard"})
    out, summary = manager.enforce(_aged())
    assert len(out) == 4
    assert summary["details"] == [] or all(d["records_affected"] == 0 for d in summary["details"])
    report = manager.evaluate(_aged())
    assert report["total_records_affected"] == 0
    assert "bounce_status" in json.dumps(report)


def test_retention_condition_on_present_column_still_filters():
    from engine.retention import RetentionManager

    manager = RetentionManager()
    manager.add_policy("drop_invalid", "last_updated", 30, "delete", condition={"email_category": "invalid"})
    out, _ = manager.enforce(_aged())
    assert list(out["first_name"]) == ["Asha", "Ben", "Dara"]


def test_retention_anonymize_targets_person_columns_only():
    from engine.retention import RetentionManager

    manager = RetentionManager()
    manager.add_policy("anon_old", "last_updated", 30, "anonymize")
    out, _ = manager.enforce(_aged())
    old = out.iloc[0]
    assert old["email"] == "[REDACTED]"
    assert old["first_name"] == "[REDACTED]"
    assert old["phone"] == "[REDACTED]"
    assert old["linkedin_url"] == "[REDACTED]"
    # not personal data: these stay as they were
    assert old["company_name"] == "Northwind Demo"
    assert old["email_category"] == "valid"
    assert old["phone_valid"] in (True, np.True_)
    # the record that is not expired is untouched
    assert out.iloc[3]["email"] == "dara.novak@harbor.example"


def test_retention_anonymize_can_write_into_a_numeric_column():
    from engine.retention import RetentionManager

    df = _aged()
    df["phone"] = [4155550101, 4155550102, 4155550103, 4155550104]
    manager = RetentionManager()
    manager.add_policy("anon_old", "last_updated", 30, "anonymize")
    out, _ = manager.enforce(df)
    assert out["phone"].iloc[0] == "[REDACTED]"
    assert out["phone"].iloc[3] == 4155550104


def test_retention_default_policies_are_added_once():
    from engine.retention import RetentionManager

    manager = RetentionManager()
    manager.get_default_policies()
    manager.get_default_policies()
    assert len(manager.policies) == 3


def test_retention_timezone_aware_dates_do_not_crash():
    from engine.retention import RetentionManager

    df = _people()
    df["last_updated"] = ["2019-01-01T00:00:00Z", "2019-06-01T10:00:00+05:30", "2099-01-01T00:00:00Z", None]
    manager = RetentionManager()
    manager.add_policy("stale", "last_updated", 90, "flag")
    report = manager.evaluate(df)
    assert report["total_records_affected"] == 2
    out, _ = manager.enforce(df)
    assert list(out["retention_status"]) == ["expired", "expired", "active", "active"]


# ---------------------------------------------------------------------------
# territory
# ---------------------------------------------------------------------------

def _regions() -> pd.DataFrame:
    df = _people()
    df["country"] = ["US", "DE", "US", None]
    df["employees"] = [50, 500, np.nan, 5000]
    return df


def test_territory_string_criteria_does_not_match_everyone():
    from engine.territory import TerritoryManager

    manager = TerritoryManager()
    manager.add_territory("US", "amy", {"country": "US"})
    out = manager.assign_territories(_regions())
    assert list(out["territory_owner"]) == ["amy", "Unassigned", "amy", "Unassigned"]


def test_territory_in_operator_is_evaluated():
    from engine.territory import TerritoryManager

    manager = TerritoryManager()
    manager.add_territory("DACH", "bo", {"country": {"operator": "in", "values": ["DE", "AT", "CH"]}})
    out = manager.assign_territories(_regions())
    assert list(out["territory"]) == ["Unassigned", "DACH", "Unassigned", "Unassigned"]


def test_territory_empty_or_unknown_criteria_match_nobody():
    from engine.territory import TerritoryDefinition

    record = {"country": "US", "employees": 50}
    assert not TerritoryDefinition("all", "amy", {}).matches(record)
    assert not TerritoryDefinition("odd", "amy", {"country": {"operator": "sounds_like", "value": "US"}}).matches(record)
    assert not TerritoryDefinition("gone", "amy", {"segment": "enterprise"}).matches(record)


def test_territory_range_rule_rejects_missing_values():
    from engine.territory import TerritoryDefinition

    rule = TerritoryDefinition("small", "amy", {"employees": {"operator": "range", "min": 0, "max": 100}})
    assert rule.matches({"employees": 50})
    assert not rule.matches({"employees": float("nan")})
    assert not rule.matches({})
    assert not rule.matches({"employees": 500})


def test_territory_bulk_transfer_missing_condition_column_moves_nobody():
    from engine.territory import TerritoryManager

    manager = TerritoryManager()
    manager.add_territory("US", "amy", {"country": ["US"]})
    df = manager.assign_territories(_regions())
    out, moved = manager.bulk_transfer(df, "amy", "zed", condition={"segment": "enterprise"})
    assert moved == 0
    assert "zed" not in set(out["territory_owner"])
    assert "error" in manager.get_transfer_log()[-1]


def test_territory_assign_works_with_duplicate_index_labels():
    from engine.territory import TerritoryManager

    manager = TerritoryManager()
    manager.add_territory("US", "amy", {"country": ["US"]})
    df = _regions()
    df.index = [7, 7, 8, 8]
    out = manager.assign_territories(df)
    assert list(out["territory_owner"]) == ["amy", "Unassigned", "amy", "Unassigned"]


# ---------------------------------------------------------------------------
# golden_record
# ---------------------------------------------------------------------------

def test_golden_record_merge_on_filtered_frame_does_not_invent_rows():
    from engine.golden_record import GoldenRecordBuilder

    df = pd.DataFrame({
        "email": ["a@northwind.example", "asha.verma@northwind.example", "x@harbor.example", "y@harbor.example"],
        "company": ["Northwind", "Northwind Demo", "Harbor Sample Co", "Harbor Sample Co"],
    })
    filtered = df[df["company"].str.startswith("Harbor")]  # index labels 2 and 3
    out, report = GoldenRecordBuilder().merge_duplicates(filtered, [(0, 1)])
    assert len(out) == 2
    assert list(out.index) == [2, 3]
    assert report["clusters_merged"] == 0

    out, report = GoldenRecordBuilder().merge_duplicates(filtered, [(2, 3)])
    assert len(out) == 1
    assert list(out.index) == [2]
    assert report["records_removed"] == 1


def test_golden_record_merge_works_with_text_index_labels():
    from engine.golden_record import GoldenRecordBuilder

    df = pd.DataFrame({
        "email": ["a@northwind.example", "asha.verma@northwind.example", "x@harbor.example"],
        "company": ["Northwind", "Northwind Demo", "Harbor Sample Co"],
    }, index=["r1", "r2", "r3"])
    out, report = GoldenRecordBuilder().merge_duplicates(df, [("r1", "r2")])
    assert list(out.index) == ["r1", "r3"]
    assert out.loc["r1", "company"] == "Northwind Demo"
    assert report["records_removed"] == 1


def test_golden_record_most_common_keeps_the_value_type():
    from engine.golden_record import GoldenRecordBuilder

    builder = GoldenRecordBuilder()
    builder.set_rule("employees", "most_common")
    golden = builder.build_golden_record([{"employees": 5}, {"employees": 5}, {"employees": 9}])
    assert golden["employees"] == 5
    assert not isinstance(golden["employees"], str)


def test_golden_record_score_rule_does_not_grab_text_columns():
    from engine.golden_record import GoldenRecordBuilder

    builder = GoldenRecordBuilder()
    assert builder._find_rule("lead_score_reason").strategy == builder.default_strategy
    assert builder._find_rule("icp_score").strategy == "highest"
    golden = builder.build_golden_record([{"lead_score": 40, "lead_score_reason": "short"},
                                          {"lead_score": 70, "lead_score_reason": "a much longer reason"}])
    assert golden["lead_score"] == 70
    assert golden["lead_score_reason"] == "a much longer reason"


def test_golden_record_nan_is_not_a_candidate_value():
    from engine.golden_record import GoldenRecordBuilder

    preview = GoldenRecordBuilder().preview_merge([{"phone": float("nan"), "title": None},
                                                  {"phone": "+1 415 555 0101", "title": None}])
    assert preview["golden_record"]["phone"] == "+1 415 555 0101"
    assert preview["field_sources"]["title"]["winning_value"] is None
    assert preview["field_sources"]["phone"]["candidates"] == [{"source": 1, "value": "+1 415 555 0101"}]


# ---------------------------------------------------------------------------
# standardization_templates
# ---------------------------------------------------------------------------

def test_templates_gtm_cleanup_keeps_number_bool_and_date_columns():
    from engine.standardization_templates import TemplateManager

    df = pd.DataFrame({
        "email": ["  Asha.Verma@Northwind.example ", "ben.okoro@northwind.example"],
        "employee_count": [50, 500],
        "is_customer": [True, False],
        "created_at": pd.to_datetime(["2024-01-01", "2024-06-01"]),
    })
    out, _ = TemplateManager().apply_template("gtm_full_cleanup", df)
    assert pd.api.types.is_integer_dtype(out["employee_count"])
    assert pd.api.types.is_bool_dtype(out["is_customer"])
    assert pd.api.types.is_datetime64_any_dtype(out["created_at"])
    assert out["email"].iloc[0] == "asha.verma@northwind.example"


def test_templates_phone_cleanup_leaves_non_phone_columns_alone():
    from engine.standardization_templates import TemplateManager

    df = pd.DataFrame({
        "phone": ["+1 (415) 555-0101 ext", "+1 415 555 0102"],
        "phone_line_type": ["mobile", "landline"],
        "phone_country": ["US", "US"],
        "is_mobile": ["yes", "no"],
        "hotel": ["Harbor Inn", "Northwind Lodge"],
    })
    out, report = TemplateManager().apply_template("phone_cleanup", df)
    assert list(out["phone_line_type"]) == ["mobile", "landline"]
    assert list(out["phone_country"]) == ["US", "US"]
    assert list(out["is_mobile"]) == ["yes", "no"]
    assert list(out["hotel"]) == ["Harbor Inn", "Northwind Lodge"]
    assert out["phone"].iloc[0] == "+1 (415) 555-0101"
    assert all(change["column"] == "phone" for change in report["changes"].values())


def test_templates_missing_values_stay_missing():
    from engine.standardization_templates import TemplateManager

    df = pd.DataFrame({"first_name": ["asha", None], "company": ["  Northwind   Demo ", np.nan]})
    manager = TemplateManager()
    out, _ = manager.apply_template("name_formatting", df)
    out, _ = manager.apply_template("company_cleanup", out)
    assert out["first_name"].iloc[0] == "Asha"
    assert pd.isna(out["first_name"].iloc[1])
    assert out["company"].iloc[0] == "Northwind Demo"
    assert pd.isna(out["company"].iloc[1])


def test_templates_ids_are_stable_and_do_not_depend_on_the_hash_seed():
    from engine.standardization_templates import StandardizationTemplate, TemplateManager

    assert StandardizationTemplate("email_cleanup").id == "tmpl_email_cleanup"
    manager = TemplateManager()
    first = manager.create_template("My Rules")
    other = manager.create_template("My-Rules")
    assert first.id != other.id
    assert manager.get_template(first.id)["name"] == "My Rules"
    assert manager.get_template(other.id)["name"] == "My-Rules"


# ---------------------------------------------------------------------------
# multi_object
# ---------------------------------------------------------------------------

def test_multi_object_missing_domains_are_not_matched_to_each_other():
    from engine.multi_object import MultiObjectCleaner

    companies = pd.DataFrame({"company": ["Northwind Demo", "Harbor Sample Co"],
                              "domain": [np.nan, "harbor.example"], "country": ["US", "DE"]})
    contacts = pd.DataFrame({"email": ["asha@elsewhere.example", "chen.li@harbor.example"],
                             "company": ["Elsewhere Test Ltd", "harbor sample co"],
                             "domain": [np.nan, "harbor.example"], "country": [np.nan, np.nan]})
    out, _, report = MultiObjectCleaner().cross_object_consistency(contacts, companies)
    assert pd.isna(out["country"].iloc[0])
    assert out["country"].iloc[1] == "DE"
    assert out["company"].iloc[1] == "Harbor Sample Co"
    assert report["orphaned_contacts"] == 1


def test_multi_object_overlap_ignores_blank_values():
    from engine.multi_object import MultiObjectCleaner

    a = pd.DataFrame({"email": ["asha@northwind.example", " ", None]})
    b = pd.DataFrame({"email": ["ASHA@northwind.example", "", None]})
    result = MultiObjectCleaner().deduplicate_across_objects(a, b)
    assert result["overlapping_records"] == 1
    assert result["sample_overlaps"] == ["asha@northwind.example"]


# ---------------------------------------------------------------------------
# match_config
# ---------------------------------------------------------------------------

def test_match_config_name_uses_first_and_last_name():
    from engine.match_config import MatchConfigManager

    manager = MatchConfigManager()
    a = {"first_name": "Asha", "last_name": "Verma", "company": "Northwind Demo"}
    b = {"first_name": "Asha", "last_name": "Okoro", "company": "Northwind Demo"}
    result = manager.profiles["standard"].compare_records(a, b)
    assert result["field_scores"]["name"]["score"] < 85
    # two colleagues with the same first name are not the same person
    assert result["is_match"] is False
    same = manager.profiles["standard"].compare_records(a, dict(a))
    assert same["field_scores"]["name"]["score"] == 100


def test_match_config_reports_when_rows_are_left_out():
    from engine.match_config import MatchConfigManager

    df = pd.DataFrame({"email": [f"person{i}@northwind.example" for i in range(8)]})
    df.loc[7, "email"] = "person0@northwind.example"
    manager = MatchConfigManager()
    with pytest.warns(UserWarning):
        matches = manager.profiles["strict"].find_matches(df, max_rows=5)
    assert matches == []
    info = manager.profiles["strict"].last_run
    assert info["truncated"] is True and info["rows_compared"] == 5 and info["rows_total"] == 8

    matches = manager.run_profile(df, "strict")
    assert len(matches) == 1
    assert manager.profiles["strict"].last_run["truncated"] is False


def test_match_config_works_on_a_text_index():
    from engine.match_config import MatchConfigManager

    df = pd.DataFrame({"email": ["asha@northwind.example", "asha@northwind.example"]}, index=["r1", "r2"])
    matches = MatchConfigManager().run_profile(df, "strict")
    assert [(m["index_a"], m["index_b"]) for m in matches] == [("r1", "r2")]


# ---------------------------------------------------------------------------
# speed_to_lead
# ---------------------------------------------------------------------------

def test_speed_to_lead_reads_fraction_icp_score_as_percent():
    from engine.speed_to_lead import SpeedToLeadEngine

    df = _people()
    df["icp_score"] = [0.95, 0.75, 0.55, 0.1]
    out, report = SpeedToLeadEngine().prioritize_leads(df)
    assert list(out["lead_priority_tier"]) == ["critical", "high", "medium", "low"]
    assert report["critical_leads"] == 1


def test_speed_to_lead_missing_score_is_not_invented():
    from engine.speed_to_lead import SpeedToLeadEngine

    df = _people()
    df["icp_score"] = [0.95, np.nan, np.nan, np.nan]
    out, _ = SpeedToLeadEngine().prioritize_leads(df)
    assert list(out["lead_priority_tier"]) == ["critical", "low", "low", "low"]


def test_speed_to_lead_keeps_every_critical_lead_and_does_not_queue_twice():
    from engine.speed_to_lead import SpeedToLeadEngine

    df = pd.DataFrame({"icp_score": [0.99] * 101})
    engine = SpeedToLeadEngine()
    engine.prioritize_leads(df)
    assert engine.get_queue_status()["queues"]["critical"] == 101
    assert engine.get_next_lead()["record_id"] == 0
    engine.prioritize_leads(df)
    assert engine.get_queue_status()["total_queued"] == 101


def test_speed_to_lead_text_index_does_not_crash():
    from engine.speed_to_lead import SpeedToLeadEngine

    df = pd.DataFrame({"icp_score": [0.99, 0.2]}, index=["lead-a", "lead-b"])
    engine = SpeedToLeadEngine()
    engine.prioritize_leads(df)
    assert engine.get_next_lead()["record_id"] == "lead-a"


def test_speed_to_lead_sla_report_uses_logged_responses():
    from engine.speed_to_lead import SpeedToLeadEngine

    engine = SpeedToLeadEngine()
    engine.prioritize_leads(pd.DataFrame({"icp_score": [0.99, 0.95, 0.2]}))
    empty = engine.get_sla_report()
    assert empty["responses_logged"] == 0
    assert empty["sla_compliance_rate"] is None

    late = engine._leads[1]
    late.created_at = (datetime.now() - timedelta(minutes=30)).isoformat()
    engine.mark_responded(0)
    engine.mark_responded(1)
    report = engine.get_sla_report()
    assert report["responses_logged"] == 2
    assert report["within_target"] == 1
    assert report["sla_compliance_rate"] == 0.5
    assert report["by_tier"]["critical"]["responses"] == 2
    assert engine.response_log[1]["response_minutes"] >= 29


# ---------------------------------------------------------------------------
# transforms
# ---------------------------------------------------------------------------

def test_transforms_concat_name_does_not_write_nan():
    from engine.transforms import concat_name

    df = pd.DataFrame({"first_name": ["Asha", None, np.nan], "last_name": [np.nan, "Okoro", None]})
    out = concat_name(df)
    assert out["full_name"].iloc[0] == "Asha"
    assert out["full_name"].iloc[1] == "Okoro"
    assert pd.isna(out["full_name"].iloc[2])


def test_transforms_timezone_accepts_iso_codes_and_names():
    from engine.transforms import add_timezone_column, detect_timezone_from_country

    assert detect_timezone_from_country("US") == "America/New_York"
    assert detect_timezone_from_country("de") == "Europe/Berlin"
    assert detect_timezone_from_country("Germany") == "Europe/Berlin"
    assert detect_timezone_from_country("United Kingdom") == "Europe/London"
    assert detect_timezone_from_country("UK") == "Europe/London"
    assert detect_timezone_from_country("Atlantis") is None
    out = add_timezone_column(pd.DataFrame({"Country": ["IN", "Japan", None]}))
    assert list(out["timezone"][:2]) == ["Asia/Kolkata", "Asia/Tokyo"]
    assert pd.isna(out["timezone"].iloc[2])


def test_transforms_linkedin_normalize_is_safe_to_run_twice():
    from engine.transforms import normalize_linkedin_column

    df = pd.DataFrame({"linkedin_url": ["HTTPS://LinkedIn.com/in/Asha-Verma/?trk=abc"]})
    once = normalize_linkedin_column(df)
    twice = normalize_linkedin_column(once)
    assert list(twice.columns) == ["linkedin_url", "linkedin_url_normalized"]
    assert twice["linkedin_url_normalized"].iloc[0] == "https://www.linkedin.com/in/asha-verma"


def test_transforms_linkedin_slug_keeps_encoded_characters():
    from engine.transforms import normalize_linkedin_url

    assert normalize_linkedin_url("https://www.linkedin.com/in/zo%C3%AB-example") == \
        "https://www.linkedin.com/in/zoë-example"
    assert normalize_linkedin_url("linkedin.com/in/asha_verma-123/") == "https://www.linkedin.com/in/asha_verma-123"


def test_transforms_split_full_name_edge_cases():
    from engine.transforms import split_full_name

    empty = split_full_name(pd.DataFrame({"full_name": pd.Series([], dtype=object)}))
    assert list(empty.columns) == ["full_name", "first_name", "last_name"]
    out = split_full_name(pd.DataFrame({"full_name": ["Asha Verma", "   ", None, "Chen"]}))
    assert list(out["first_name"].fillna("")) == ["Asha", "", "", "Chen"]
    assert list(out["last_name"].fillna("")) == ["Verma", "", "", ""]


def test_transforms_email_pattern_blank_names_do_not_crash():
    from engine.transforms import detect_email_pattern

    df = pd.DataFrame({
        "email_normalized": ["asha.verma@northwind.example", "x@northwind.example", "ben.okoro@northwind.example"],
        "first_name": ["Asha", " ", np.nan],
        "last_name": ["Verma", "Okoro", "Okoro"],
    })
    out = detect_email_pattern(df)
    assert list(out["email_pattern"]) == ["first.last"] * 3


def test_transforms_revenue_range_for_a_tiny_company_is_not_zero_to_zero():
    from engine.transforms import revenue_estimate_from_employees

    result = revenue_estimate_from_employees(2)
    assert result["estimated_revenue"] == 400000
    assert result["estimated_revenue_range"] == "$400K-$800K"
    assert revenue_estimate_from_employees(50)["estimated_revenue_range"] == "$10M-$20M"
    assert revenue_estimate_from_employees(float("nan"))["estimated_revenue"] is None


# ---------------------------------------------------------------------------
# tld_country
# ---------------------------------------------------------------------------

def test_tld_country_dot_co_is_not_colombia():
    from engine.tld_country import country_from_tld

    # made-up names under real country endings: the ending is what is tested
    assert country_from_tld("asha@northwind-sample-demo.co") is None
    assert country_from_tld("info@northwind-sample-demo.com.co")["country_code"] == "CO"
    assert country_from_tld("team@northwind.example") is None
    assert country_from_tld("hello@harbor-sample-demo.de")["country_code"] == "DE"
    assert country_from_tld("hello@harbor-sample-demo.co.uk")["country_code"] == "GB"


def test_tld_country_region_table_has_one_entry_per_country():
    import ast
    import inspect

    import engine.tld_country as module

    tree = ast.parse(inspect.getsource(module))
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            keys = [k.value for k in node.keys if isinstance(k, ast.Constant)]
            assert len(keys) == len(set(keys)), [k for k in keys if keys.count(k) > 1]


def test_tld_country_fills_names_when_the_column_holds_names():
    from engine.tld_country import populate_country_from_email

    df = pd.DataFrame({
        "email": ["a@harbor-sample-demo.de", "b@harbor-sample-demo.fr", "c@northwind.example",
                  "d@harbor-sample-demo.it"],
        "country": ["Germany", None, "United States", "Italy"],
    })
    out, report = populate_country_from_email(df)
    assert list(out["country"]) == ["Germany", "France", "United States", "Italy"]
    assert report["records_enriched"] == 1


def test_tld_country_fills_codes_when_the_column_holds_codes():
    from engine.tld_country import populate_country_from_email

    df = pd.DataFrame({"email": ["a@harbor-sample-demo.de", "b@harbor-sample-demo.fr"], "country": ["DE", None]})
    out, _ = populate_country_from_email(df)
    assert list(out["country"]) == ["DE", "FR"]


def test_tld_country_can_fill_an_all_empty_numeric_country_column():
    from engine.tld_country import populate_country_from_email

    df = pd.DataFrame({"email": ["a@harbor-sample-demo.de", "b@northwind.example"], "country": [np.nan, np.nan]},
                      index=["r1", "r2"])
    out, report = populate_country_from_email(df)
    assert out.loc["r1", "country"] == "DE"
    assert pd.isna(out.loc["r2", "country"])
    assert report["email_column_used"] == "email"


def test_tld_country_does_not_use_email_category_as_the_email_column():
    from engine.tld_country import populate_country_from_email

    df = pd.DataFrame({"email_category": ["valid", "valid"],
                       "work_email": ["a@harbor-sample-demo.de", "b@harbor-sample-demo.fr"]})
    out, report = populate_country_from_email(df)
    assert report["email_column_used"] == "work_email"
    assert list(out["country_from_tld"]) == ["DE", "FR"]


# ---------------------------------------------------------------------------
# jurisdiction
# ---------------------------------------------------------------------------

def test_jurisdiction_column_name_case_and_prefix_do_not_break_detection():
    from engine.jurisdiction import JurisdictionManager

    for column in ("Country", "mailing_country"):
        df = pd.DataFrame({"email": ["a@harbor.example", "b@harbor.example"], column: ["DE", "JP"]})
        out, report = JurisdictionManager().assess_dataframe(df)
        assert list(out["jurisdiction"]) == ["GDPR", "NONE"], column
        assert list(out["requires_consent"]) == [True, False]
        assert report["gdpr_records"] == 1


def test_jurisdiction_accepts_country_names():
    from engine.jurisdiction import JurisdictionManager

    manager = JurisdictionManager()
    assert manager.detect_jurisdiction({"country": "Germany"}) == ["GDPR"]
    assert manager.detect_jurisdiction({"country": "germany "}) == ["GDPR"]
    assert manager.detect_jurisdiction({"country": "Brazil"}) == ["LGPD"]
    assert manager.detect_jurisdiction({"country": "United States", "state": "California"}) == ["CCPA"]
    assert manager.detect_jurisdiction({"country": "US", "state": "NY"}) == ["NONE"]
    assert manager.detect_jurisdiction({"country": float("nan")}) == ["NONE"]


def test_jurisdiction_compliance_reads_the_consent_column():
    from engine.jurisdiction import JurisdictionManager

    manager = JurisdictionManager()
    base = pd.DataFrame({"email": ["a@harbor.example", "b@harbor.example"], "country": ["DE", "FR"]})

    no_consent_column = manager.check_compliance(base, "GDPR")
    assert no_consent_column["compliant"] is False

    all_consented = base.assign(consent_status=["granted", "granted"])
    assert manager.check_compliance(all_consented, "GDPR")["compliant"] is True

    one_missing = base.assign(consent_status=["granted", None])
    result = manager.check_compliance(one_missing, "GDPR")
    assert result["compliant"] is False
    assert any("1" in issue["issue"] for issue in result["issues"])


def test_jurisdiction_makes_no_invented_retention_claim():
    from engine.jurisdiction import JURISDICTIONS, JurisdictionManager

    assert JURISDICTIONS["GDPR"]["retention_max_days"] is None
    df = pd.DataFrame({"email": ["a@harbor.example"], "country": ["DE"], "created_date": ["2015-01-01"],
                       "consent_status": ["granted"]})
    result = JurisdictionManager().check_compliance(df, "GDPR")
    assert "730" not in json.dumps(result)
    assert result["compliant"] is True


def test_jurisdiction_company_name_is_not_personal_data():
    from engine.jurisdiction import JurisdictionManager

    df = pd.DataFrame({"company_name": ["Northwind Demo"], "country": ["DE"]})
    result = JurisdictionManager().check_compliance(df, "GDPR")
    assert result["compliant"] is True
    assert result["issues"] == []


# ---------------------------------------------------------------------------
# negative_scoring
# ---------------------------------------------------------------------------

def test_negative_scoring_reads_fraction_icp_score_and_invents_no_score(monkeypatch):
    from engine.negative_scoring import NegativeScoringEngine

    # a made-up free mailbox domain stands in for the real providers on the list
    monkeypatch.setattr("engine.negative_scoring.FREE_MAIL_DOMAINS", {"freemail.example"}, raising=False)
    df = pd.DataFrame({
        "email": ["asha.verma@northwind.example", "ben.okoro@freemail.example", "chen.li@harbor.example"],
        "company": ["Northwind Demo", "Northwind Demo", "Harbor Sample Co"],
        "title": ["Marketing Specialist", "Director of Sales", "Data Analyst"],
        "icp_score": [0.9, 0.8, np.nan],
    })
    scored, report = NegativeScoringEngine().apply_negative_scoring(df)
    adjusted = scored["adjusted_score"].tolist()
    assert adjusted[0] == 90          # no penalty, 0.9 read as 90
    assert adjusted[1] == 65          # 80 minus 15 for the free mailbox, not 0
    assert math.isnan(adjusted[2])    # no score in, no score out (not 50)
    assert report["records_penalized"] == 1


def test_negative_scoring_intern_keyword_is_whole_word():
    from engine.negative_scoring import NegativeScoringEngine

    df = pd.DataFrame({
        "email": ["a@northwind.example", "b@northwind.example", "c@northwind.example"],
        "company": ["Northwind Demo"] * 3,
        "title": ["Internal Communications Manager", "International Sales Director", "Marketing Intern"],
    })
    scored, report = NegativeScoringEngine().apply_negative_scoring(df)
    assert scored["negative_score"].tolist() == [0, 0, -20]
    assert report["signal_hits"] == {"intern_title": 1}


def test_negative_scoring_role_based_check_reads_the_whole_mailbox_name():
    from engine.negative_scoring import NegativeScoringEngine

    df = pd.DataFrame({
        "email": ["salesh@northwind.example", "infotech.lead@northwind.example", "sales@northwind.example",
                  "info2@northwind.example", "no-reply@northwind.example"],
        "company": ["Northwind Demo"] * 5,
        "title": ["Account Manager"] * 5,
    })
    scored, _ = NegativeScoringEngine().apply_negative_scoring(df)
    assert scored["negative_score"].tolist() == [0, 0, -20, -20, -20]


def test_negative_scoring_works_on_a_duplicate_index_and_twice():
    from engine.negative_scoring import NegativeScoringEngine

    df = pd.DataFrame({"email": ["sales@northwind.example", "asha@northwind.example"],
                       "company": ["Northwind Demo", None], "title": ["Manager", "Manager"],
                       "icp_score": [0.5, 0.5]}, index=[7, 7])
    engine = NegativeScoringEngine()
    once, _ = engine.apply_negative_scoring(df)
    twice, _ = engine.apply_negative_scoring(once)
    assert once["negative_score"].tolist() == [-20, -10]
    assert twice["adjusted_score"].tolist() == [30, 40]
    assert twice["negative_signal_count"].tolist() == [1, 1]


# ---------------------------------------------------------------------------
# scoring_audit
# ---------------------------------------------------------------------------

def test_scoring_audit_reads_icp_score_as_a_fraction():
    from engine.scoring_audit import ScoringAuditTrail

    df = _people()
    df["icp_score"] = [0.92, 0.85, 0.3, 0.1]
    df["icp_tier"] = ["Tier A", "Tier A", "Tier D", "Tier D"]
    explanations = ScoringAuditTrail().explain_scores(df)
    first = explanations[0]
    assert first["score"] == 0.92
    assert first["score_percent"] == 92
    icp_factor = [f for f in first["factors"] if f["factor"] == "icp_fit"][0]
    assert icp_factor["reason"] == "ICP fit score: 92/100"
    assert icp_factor["impact"] == "positive"
    low = [f for f in explanations[3]["factors"] if f["factor"] == "icp_fit"][0]
    assert low["reason"] == "ICP fit score: 10/100" and low["impact"] == "negative"


def test_scoring_audit_breakdown_comes_from_the_icp_dimension_scores():
    from engine.icp import score_icp_dataframe
    from engine.scoring_audit import ScoringAuditTrail

    df = score_icp_dataframe(_people())
    explanations = ScoringAuditTrail().explain_scores(df)
    first = explanations[0]
    assert first["source"] == "icp_dimensions"
    names = {factor["factor"] for factor in first["factors"]}
    dimension_columns = {c for c in df.columns if c.startswith("icp_") and c not in ("icp_score", "icp_tier")}
    assert names == dimension_columns
    for factor in first["factors"]:
        assert factor["points"] == df.iloc[0][factor["factor"]]


def test_scoring_audit_breakdown_comes_from_the_scoring_model():
    from engine.scoring_audit import ScoringAuditTrail
    from engine.scoring_models import create_gtm_scoring_model

    model = create_gtm_scoring_model()
    df = _people().assign(employee_count=[250, 20, 800, 3000], industry=["SaaS", "Retail", "Software", "Finance"])
    scored = model.score_dataframe(df)
    explanations = ScoringAuditTrail().explain_scores(scored)
    last = explanations[3]
    assert last["source"] == "scoring_model:gtm_lead_score"
    expected = model.score_record(df.iloc[3].to_dict())["breakdown"]
    assert [(f["factor"], f["points"]) for f in last["factors"]] == [(b["criterion"], b["points"]) for b in expected]
    assert last["score"] == scored.iloc[3]["gtm_lead_score_score"]


def test_scoring_audit_says_when_it_has_no_stored_breakdown():
    from engine.scoring_audit import ScoringAuditTrail

    df = _people().assign(lead_score=[10, 20, 30, np.nan])
    explanations = ScoringAuditTrail().explain_scores(df, score_col="lead_score")
    assert explanations[0]["source"] == "record_signals"
    assert "note" in explanations[0]
    assert explanations[3]["score"] is None  # a missing score is not reported as 0
    seniority = [f for f in explanations[1]["factors"] if f["factor"] == "seniority"][0]
    assert seniority["impact"] == "positive"  # Director of Sales
    # "Marketing Specialist" holds no senior keyword
    assert [f for f in explanations[0]["factors"] if f["factor"] == "seniority"][0]["impact"] == "neutral"


def test_scoring_audit_keeps_text_index_labels():
    from engine.scoring_audit import ScoringAuditTrail

    df = _people().assign(lead_score=[10, 20, 30, 40])
    df.index = ["lead-a", "lead-b", "lead-c", "lead-d"]
    explanations = ScoringAuditTrail().explain_scores(df, score_col="lead_score")
    assert [e["record_index"] for e in explanations] == ["lead-a", "lead-b", "lead-c", "lead-d"]
    assert ScoringAuditTrail().explain_scores(_people().assign(lead_score=[1, 2, 3, 4]),
                                              score_col="lead_score")[2]["record_index"] == 2


# ---------------------------------------------------------------------------
# signals
# ---------------------------------------------------------------------------

def test_signals_icp_fit_fires_for_fraction_scores():
    from engine.signals import SignalEngine

    df = pd.DataFrame({"icp_score": [0.92, 0.71, 0.4, np.nan]})
    out = SignalEngine().detect_signals(df)
    assert out["signal_icp_fit"].tolist() == [1, 1, 0, 0]


def test_signals_recency_reads_timezone_aware_dates():
    from engine.signals import SignalEngine

    recent = (datetime.utcnow() - timedelta(days=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
    df = pd.DataFrame({"last_activity_date": [recent, "2019-03-01T10:00:00Z", None, "2019-03-01"]})
    out = SignalEngine().detect_signals(df)
    assert out["signal_recent_activity"].tolist() == [1, 0, 0, 0]


def test_signals_summary_of_an_empty_frame_has_no_nan():
    from engine.signals import SignalEngine

    engine = SignalEngine()
    out = engine.detect_signals(pd.DataFrame({"title": pd.Series([], dtype=object)}))
    summary = engine.get_signal_summary(out)
    json.dumps(summary, allow_nan=False)
    assert summary["avg_signal_score"] == 0


def test_signals_title_patterns_are_whole_words():
    from engine.signals import SignalEngine

    df = pd.DataFrame({"title": ["MVP Program Coordinator", "VP of Sales", None, "C++ Developer"]})
    engine = SignalEngine()
    engine.add_signal("cpp", "pattern_match", {"field": "title", "patterns": ["c++"]})
    out = engine.detect_signals(df)
    assert out["signal_hiring_signal"].tolist() == [0, 1, 0, 0]
    assert out["signal_cpp"].tolist() == [0, 0, 0, 1]


def test_signals_composite_signal_fires_and_same_name_is_not_added_twice():
    from engine.signals import SignalEngine

    engine = SignalEngine()
    count = len(engine.signals)
    for _ in range(2):
        engine.add_signal("big_or_fit", "composite", {"signals": ["enterprise_size", "icp_fit"]})
    assert len(engine.signals) == count + 1
    out = engine.detect_signals(pd.DataFrame({"employee_count": [5000, 10, 10], "icp_score": [0.1, 0.9, 0.1]}))
    assert out["signal_big_or_fit"].tolist() == [1, 1, 0]


# ---------------------------------------------------------------------------
# sync_conflict
# ---------------------------------------------------------------------------

def test_sync_conflict_ranks_long_stage_labels():
    from engine.sync_conflict import SyncConflictResolver

    resolver = SyncConflictResolver()
    result = resolver.resolve_conflict("lifecycle_stage", "sales_qualified", "lead")
    assert result["winner"] == "source"
    result = resolver.resolve_conflict("lifecycle_stage", "lead", "marketing_qualified")
    assert result["winner"] == "crm"
    result = resolver.resolve_conflict("lifecycle_stage", "Marketing Qualified Lead", "SQL")
    assert result["winner"] == "crm"
    result = resolver.resolve_conflict("lifecycle_stage", "mql", "customer")
    assert result["winner"] == "crm"


def test_sync_conflict_manual_strategy_flags_for_review_and_keeps_crm_value():
    from engine.sync_conflict import SyncConflictResolver

    resolver = SyncConflictResolver()
    resolver.set_rule("owner", "manual")
    result = resolver.resolve_record({"owner": "asha", "city": "Pune"}, {"owner": "ben", "city": "Pune"})
    conflict = result["conflicts"][0]
    assert conflict["winner"] == "manual_review"
    assert conflict["needs_review"] is True
    assert result["resolved_record"]["owner"] == "ben"   # nothing is overwritten before a person decides
    assert result["needs_review"] == ["owner"]


def test_sync_conflict_company_name_uses_the_company_rule_not_the_name_rule():
    from engine.sync_conflict import SyncConflictResolver

    resolver = SyncConflictResolver()
    assert resolver.resolve_conflict("company_name", "Northwind Demo", "Northwind")["strategy"] == "most_recent"
    assert resolver.resolve_conflict("first_name", "Asha", "A")["strategy"] == "most_complete"
    assert resolver.resolve_conflict("email_status", "valid", "unknown")["strategy"] == "most_recent"
    assert resolver.resolve_conflict("username", "asha", "averma")["strategy"] == "most_recent"


def test_sync_conflict_missing_values_never_win():
    from engine.sync_conflict import SyncConflictResolver

    result = SyncConflictResolver().resolve_record({"title": float("nan"), "phone": None},
                                                   {"title": "Data Analyst", "phone": "+1 415 555 0142"})
    assert result["conflicts_found"] == 0
    assert result["resolved_record"] == {"title": "Data Analyst", "phone": "+1 415 555 0142"}


# ---------------------------------------------------------------------------
# rules
# ---------------------------------------------------------------------------

def test_rules_overall_score_is_the_share_of_passing_values():
    from engine.rules import run_validation_rules

    emails = [f"person{i}@northwind.example" for i in range(999)] + ["not-an-email"]
    result = run_validation_rules(pd.DataFrame({"email": emails}))
    assert result["overall_score"] == 99.9          # one bad value in 1,000, two rules, both read every row
    assert result["rules_failing"] == 1 and result["rules_passing"] == 1
    assert result["status"] == "warn"


def test_rules_not_future_date_reads_timezone_aware_values():
    from engine.rules import validate_column

    series = pd.Series(["2099-01-01T00:00:00Z", "2020-05-01T00:00:00Z", "2020-05-01"], name="created_at")
    result = validate_column(series, "not_future_date")
    assert result["failing"] == 1
    assert result["failing_indices"] == [0]


def test_rules_numeric_range_counts_text_as_failing_instead_of_raising():
    from engine.rules import validate_column

    series = pd.Series([5, "abc", 500, None], name="employee_count")
    result = validate_column(series, "numeric_range", min_val=1, max_val=100)
    assert result["failing"] == 2
    assert result["failing_indices"] == [1, 2]


def test_rules_auto_detection_uses_whole_column_names():
    from engine.rules import _auto_detect_rules

    df = pd.DataFrame({
        "email": ["a@northwind.example"], "hotel": ["Harbor Inn"], "candidate_id": [12345],
        "phone": ["+1 415 555 0142"], "created_date": ["2026-01-05"], "email_category": ["valid"],
    })
    detected = {entry["column"]: entry["rules"] for entry in _auto_detect_rules(df)}
    assert "hotel" not in detected
    assert "candidate_id" not in detected
    assert "email_category" not in detected
    assert detected["phone"] == ["valid_phone"]
    assert detected["created_date"] == ["date_format"]
    assert detected["email"] == ["not_null", "valid_email"]


def test_rules_float_phone_is_valid_and_empty_frame_does_not_crash():
    from engine.rules import run_validation_rules, validate_column

    assert validate_column(pd.Series([4155550142.0, None], name="phone"), "valid_phone")["failing"] == 1
    result = run_validation_rules(pd.DataFrame({"email": pd.Series([], dtype=object)}))
    assert result["overall_score"] == 100
    json.dumps(result, allow_nan=False)


# ---------------------------------------------------------------------------
# lookalike
# ---------------------------------------------------------------------------

def _accounts() -> pd.DataFrame:
    return pd.DataFrame({
        "company": [f"Sample Account {i}" for i in range(8)],
        "industry": ["SaaS", "SaaS", "SaaS", "Retail", "Retail", "SaaS", "Retail", "SaaS"],
        "employee_count": [200, 300, 250, 20, 30, 220, 15, 280],
        "title": ["Director of Sales", "Coordinator", "Director of Sales", "Coordinator",
                  "Coordinator", "Director of Sales", "Coordinator", "Chief Executive Officer"],
        "icp_tier": ["Tier A", "Tier A", "Tier B", "Tier D", "Tier D", "Tier B", "Tier D", "Tier C"],
    })


def test_lookalike_seed_filter_accepts_short_tier_label():
    from engine.lookalike import find_lookalikes, segment_by_similarity

    df = _accounts()
    result = find_lookalikes(df, seed_filter={"icp_tier": "A"}, top_n=3)
    assert len(result) == 3
    assert not set(result.index) & {0, 1}          # the two seeds are left out
    assert result["lookalike_score"].max() > 0
    info = segment_by_similarity(df, seed_filter={"icp_tier": "A"})
    assert info["seed_count"] == 2
    assert info["total_scored"] == 6


def test_lookalike_seed_filter_on_missing_column_matches_nothing_and_reports_it():
    from engine.lookalike import find_lookalikes, segment_by_similarity

    df = _accounts()
    result = find_lookalikes(df, seed_filter={"segment": "gold"}, top_n=5)
    assert len(result) == 0
    assert "segment" in result.attrs["error"]
    info = segment_by_similarity(df, seed_filter={"segment": "gold"})
    assert info["total_scored"] == 0 and "error" in info
    assert info["avg_similarity"] is None
    json.dumps(info, allow_nan=False)
    assert len(find_lookalikes(df, seed_filter={}, top_n=5)) == 0


def test_lookalike_zero_seeds_returns_no_rows_instead_of_the_first_rows():
    from engine.lookalike import find_lookalikes

    result = find_lookalikes(_accounts(), seed_filter={"icp_tier": "Tier Z"}, top_n=5)
    assert len(result) == 0
    assert "lookalike_score" in result.columns


def test_lookalike_title_features_use_whole_words():
    from engine.lookalike import compute_similarity_features

    features = compute_similarity_features(pd.DataFrame({
        "title": ["Director of Sales", "Project Coordinator", "Chief Technology Officer", None, "VP Marketing"]}))
    assert features["is_executive"].tolist() == [0, 0, 1, 0, 0]
    assert features["is_director"].tolist() == [1, 0, 0, 0, 0]
    assert features["is_vp"].tolist() == [0, 0, 0, 0, 1]


# ---------------------------------------------------------------------------
# scoring_models
# ---------------------------------------------------------------------------

def test_scoring_models_is_empty_condition_is_implemented():
    from engine.scoring_models import ScoringModel

    model = ScoringModel("demo").add_boolean_criterion("email", true_points=10)
    model.add_negative_criterion("phone", "is_empty", 4, label="No phone")
    with_phone = model.score_record({"email": "a@northwind.example", "phone": "+1 415 555 0142"})
    without = model.score_record({"email": "a@northwind.example", "phone": float("nan")})
    blank = model.score_record({"email": "a@northwind.example", "phone": "  "})
    assert with_phone["raw_points"] == 10
    assert without["raw_points"] == 6 and blank["raw_points"] == 6


def test_scoring_models_equals_does_not_fire_on_a_missing_field():
    from engine.scoring_models import ScoringModel

    model = ScoringModel("demo").add_boolean_criterion("email", true_points=10)
    model.add_negative_criterion("status", "equals", 5)                 # no value given
    model.add_negative_criterion("email_category", "equals", 5, value="invalid")
    assert model.score_record({"email": "a@northwind.example"})["raw_points"] == 10
    assert model.score_record({"email": "a@northwind.example", "status": None,
                               "email_category": float("nan")})["raw_points"] == 10
    assert model.score_record({"email": "a@northwind.example", "email_category": "Invalid"})["raw_points"] == 5


def test_scoring_models_ascending_tiers_from_dict_still_rank():
    from engine.scoring_models import ScoringModel

    model = ScoringModel.from_dict({
        "name": "demo",
        "criteria": [{"type": "boolean", "field": "email", "true_points": 10, "false_points": 0,
                      "weight": 1.0, "label": "email"}],
        "tiers": [{"tier": "D", "min_score": 0}, {"tier": "C", "min_score": 40},
                  {"tier": "B", "min_score": 60}, {"tier": "A", "min_score": 80}],
    })
    assert model.score_record({"email": "a@northwind.example"})["tier"] == "A"
    assert model.score_record({"email": None})["tier"] == "D"


def test_scoring_models_title_keywords_are_whole_words():
    from engine.scoring_models import create_gtm_scoring_model

    model = create_gtm_scoring_model()

    def title_points(title):
        result = model.score_record({"title": title})
        return {b["criterion"]: b["points"] for b in result["breakdown"]}

    assert title_points("SVP Sales")["Seniority Level"] == pytest.approx(9 * 1.3)
    assert title_points("Director of Sales")["Seniority Level"] == pytest.approx(8 * 1.3)   # not "cto"
    assert title_points("Project Coordinator")["Seniority Level"] == 0                      # not "coo"
    assert "Intern Title" not in title_points("Internal Audit Manager")
    assert "Intern Title" not in title_points("International Sales Manager")
    assert title_points("Marketing Intern")["Intern Title"] == -3


def test_scoring_models_missing_values_and_empty_criteria_do_not_crash():
    from engine.scoring_models import ScoringModel

    model = ScoringModel("demo")
    model.add_numeric_criterion("employee_count", [])
    model.add_boolean_criterion("phone", true_points=5)
    result = model.score_record({"employee_count": pd.NA, "phone": pd.NA})
    assert result["score"] == 0
    frame = model.score_dataframe(pd.DataFrame({"phone": ["+1 415 555 0142", None]}))
    assert frame["demo_score"].tolist() == [100, 0]


# ---------------------------------------------------------------------------
# identity
# ---------------------------------------------------------------------------

def test_identity_same_email_in_another_case_is_one_entity():
    from engine.identity import IdentityGraph

    graph = IdentityGraph()
    first = graph.resolve({"email": "Asha.Verma@Northwind.example"})
    second = graph.resolve({"email": "asha.verma@northwind.example"})
    assert first == second
    assert graph.get_stats()["total_entities"] == 1
    assert graph.search("ASHA.VERMA@northwind.example")[0]["entity_id"] == first


def test_identity_same_linkedin_and_float_phone_resolve_to_one_entity():
    from engine.identity import IdentityGraph

    graph = IdentityGraph()
    a = graph.resolve({"linkedin_url": "https://www.linkedin.com/in/Asha-Verma"})
    b = graph.resolve({"linkedin_url": "https://www.linkedin.com/in/asha-verma"})
    assert a == b
    c = graph.resolve({"phone": 4155550142.0})
    d = graph.resolve({"phone": "415-555-0142"})
    assert c == d


def test_identity_merge_keeps_the_domain_index_usable():
    from engine.identity import IdentityGraph

    graph = IdentityGraph()
    one = graph.resolve({"email": "asha.verma@northwind.example", "first_name": "Asha", "last_name": "Verma"})
    two = graph.resolve({"email": "ben.okoro@northwind.example", "first_name": "Ben", "last_name": "Okoro"})
    assert graph.merge_entities(one, two) == one
    # a later record in the same domain must not hit the removed entity
    three = graph.resolve({"email": "a.verma@northwind.example", "first_name": "Asha", "last_name": "Verma"})
    assert three == one
    four = graph.resolve({"email": "chen.li@northwind.example", "first_name": "Chen", "last_name": "Li"})
    assert four not in (one, two)
    assert graph.resolve({"email": "ben.okoro@northwind.example"}) == one
    assert graph.get_golden_record(one)["first_name"] == "Asha"   # the survivor keeps its own values


def test_identity_merging_an_entity_with_itself_changes_nothing():
    from engine.identity import IdentityGraph

    graph = IdentityGraph()
    one = graph.resolve({"email": "asha.verma@northwind.example"})
    assert graph.merge_entities(one, one) == one
    assert one in graph.nodes
    assert graph.resolve({"email": "asha.verma@northwind.example"}) == one
    assert graph.get_golden_record(one)["emails"] == ["asha.verma@northwind.example"]


def test_identity_no_fuzzy_merge_inside_free_mail_domains_or_on_missing_names(monkeypatch):
    from engine.identity import IdentityGraph

    # a made-up free mailbox domain stands in for the real providers on the list
    monkeypatch.setattr("engine.identity.FREE_MAIL_DOMAINS", {"freemail.example"}, raising=False)
    graph = IdentityGraph()
    a = graph.resolve({"email": "asha.verma@freemail.example", "first_name": "Asha", "last_name": "Verma"})
    b = graph.resolve({"email": "ashu.verma@freemail.example", "first_name": "Ashu", "last_name": "Verma"})
    assert a != b

    graph = IdentityGraph()
    a = graph.resolve({"email": "ann@northwind.example", "first_name": "Ann", "last_name": "Smith"})
    b = graph.resolve({"email": "smith2@northwind.example", "first_name": float("nan"), "last_name": "Smith"})
    assert a != b

    # in a business domain a small spelling difference still merges
    graph = IdentityGraph()
    a = graph.resolve({"email": "asha.verma@northwind.example", "first_name": "Asha", "last_name": "Verma"})
    b = graph.resolve({"email": "a.verma@northwind.example", "first_name": "Asha", "last_name": "Verrma"})
    assert a == b


# ---------------------------------------------------------------------------
# phone_intelligence
# ---------------------------------------------------------------------------

def test_phone_intelligence_float_phone_keeps_its_digits():
    from engine.phone_intelligence import analyze_phones_in_df

    df = pd.DataFrame({"phone": [4155550142.0, None], "country": ["US", "US"]})
    out, report = analyze_phones_in_df(df)
    assert out["phone_formatted"].tolist()[0] == "+14155550142"
    assert out["phone_valid"].tolist() == [True, False]
    assert report["valid_count"] == 1


def test_phone_intelligence_uk_mobile_is_mobile():
    import phonenumbers
    from engine.phone_intelligence import analyze_phone

    example = phonenumbers.example_number_for_type("GB", phonenumbers.PhoneNumberType.MOBILE)
    number = phonenumbers.format_number(example, phonenumbers.PhoneNumberFormat.E164)
    result = analyze_phone(number)
    assert result["valid"] is True
    assert result["line_type"] == "mobile" and result["is_mobile"] is True
    assert result["country_code"] == "44"
    assert analyze_phone("+44 20 7946 0018")["line_type"] == "landline"


def test_phone_intelligence_ten_digits_without_a_country_get_no_plus_one():
    from engine.phone_intelligence import analyze_phone, analyze_phones_in_df

    # ten digits from the UK range kept free for fiction (020 7946 0xxx), written without the leading 0
    result = analyze_phone("2079460018")
    assert result["valid"] is False
    assert result["reason"] == "country_unknown"
    assert result["formatted"] == "2079460018"
    assert result["country_code"] == ""
    # with the country known the same digits are read as a national number
    assert analyze_phone("2079460018", default_region="GB")["formatted"] == "+442079460018"
    out, _ = analyze_phones_in_df(pd.DataFrame({"phone": ["2079460018"], "country": ["United Kingdom"]}))
    assert out["phone_formatted"].tolist() == ["+442079460018"]
    assert out["phone_country"].tolist() == ["GB"]


def test_phone_intelligence_marks_the_activity_score_as_not_measured():
    from engine.phone_intelligence import analyze_phone, analyze_phones_in_df

    result = analyze_phone("+1 415 555 0142")
    assert result["valid"] is True
    assert result["activity_score_simulated"] is True
    assert "note" in result
    assert result["line_type"] == "landline_or_mobile"   # the US plan does not tell the two apart
    assert result["is_mobile"] is False
    _, report = analyze_phones_in_df(pd.DataFrame({"phone": ["+1 415 555 0142"]}))
    assert report["simulated_fields"] == ["phone_activity_score"]


def test_phone_intelligence_column_detection_skips_hotel_and_its_own_columns():
    from engine.phone_intelligence import analyze_phones_in_df

    df = pd.DataFrame({"hotel": ["Harbor Inn"], "work_phone": ["+1 415 555 0142"]})
    once, report = analyze_phones_in_df(df)
    assert report["phone_column_used"] == "work_phone"
    twice, report = analyze_phones_in_df(once)
    assert report["phone_column_used"] == "work_phone"
    _, report = analyze_phones_in_df(pd.DataFrame({"hotel": ["Harbor Inn"]}))
    assert "error" in report


# ---------------------------------------------------------------------------
# routing
# ---------------------------------------------------------------------------

def test_routing_missing_number_passes_no_numeric_condition():
    from engine.routing import RoutingRule

    above = RoutingRule("big", "asha", [{"field": "employees", "operator": "greater_than", "value": 100}])
    below = RoutingRule("small", "ben", [{"field": "employees", "operator": "less_than", "value": 100}])
    for missing in (float("nan"), None, "", "n/a"):
        assert above.matches({"employees": missing}) is False
        assert below.matches({"employees": missing}) is False
    assert above.matches({"employees": 250}) is True
    assert below.matches({"employees": "40"}) is True


def test_routing_unknown_operator_and_empty_conditions_match_nothing():
    from engine.routing import RoutingEngine

    engine = RoutingEngine()
    engine.add_rule("typo", "asha", [{"field": "country", "operator": "equalz", "value": "US"}])
    engine.add_rule("empty", "ben", [])
    engine.add_rule("no_column", "chen", [{"field": "region", "operator": "equals", "value": "EMEA"}])
    df = pd.DataFrame({"country": ["US", "DE"]})
    routed = engine.route_dataframe(df)
    assert routed["assigned_owner"].tolist() == ["unassigned", "unassigned"]
    errors = engine.get_stats()["rule_errors"]
    assert set(errors) == {"typo", "empty", "no_column"}


def test_routing_territory_criteria_accept_a_plain_string():
    from engine.routing import RoutingEngine

    engine = RoutingEngine()
    engine.add_territory("US", "asha", {"country": "US"})
    engine.add_territory("DACH", "ben", {"country": ["DE", "AT", "CH"]})
    engine.add_territory("nothing", "chen", {})
    df = pd.DataFrame({"country": ["us", "AT", "FR", None]})
    routed = engine.route_dataframe(df)
    assert routed["assigned_owner"].tolist() == ["asha", "ben", "unassigned", "unassigned"]


def test_routing_in_operator_takes_a_list_and_same_rule_is_not_added_twice():
    from engine.routing import RoutingEngine

    engine = RoutingEngine()
    for _ in range(3):
        engine.add_rule("emea", "asha", [{"field": "country", "operator": "in", "value": ["DE", "FR"]}])
    assert len(engine.rules) == 1
    routed = engine.route_dataframe(pd.DataFrame({"country": ["DE", "US", "fr"]}))
    assert routed["assigned_owner"].tolist() == ["asha", "unassigned", "asha"]


# ---------------------------------------------------------------------------
# hiring_signals
# ---------------------------------------------------------------------------

def test_hiring_signals_leadership_flag_reads_leadership_levels():
    from engine.hiring_signals import HiringSignalDetector

    detector = HiringSignalDetector()
    detector.record_posting("Northwind Demo", "Senior Software Engineer")
    assert detector.get_company_analysis("Northwind Demo")["has_leadership_hires"] is False
    detector.record_posting("Northwind Demo", "VP of Engineering")
    assert detector.get_company_analysis("Northwind Demo")["has_leadership_hires"] is True


def test_hiring_signals_title_keywords_are_whole_words():
    from engine.hiring_signals import HiringSignalDetector

    detector = HiringSignalDetector()
    assert detector._detect_seniority("Director of Sales") == "director"      # not "cto"
    assert detector._detect_seniority("Project Coordinator") == "individual_contributor"  # not "coo"
    assert detector._detect_seniority("Chief Technology Officer") == "c_level"
    assert detector._classify_department("Email Marketing Manager") == "marketing"   # not "ai"
    assert detector._classify_department("Recruiter") == "hr"                         # not "ui"
    assert detector._classify_department("Machine Learning Engineer") == "data"
    assert detector._classify_department("AI Researcher") == "data"
    result = detector.record_posting("Northwind Demo", None)
    assert result["posting"]["department"] == "other"


# ---------------------------------------------------------------------------
# job_changes
# ---------------------------------------------------------------------------

def _job_frame(titles, companies=None):
    count = len(titles)
    return pd.DataFrame({
        "email": [f"person{i}@northwind.example" for i in range(count)],
        "title": titles,
        "company": companies or ["Northwind Demo"] * count,
    })


def test_job_changes_rank_decides_promotion_not_keyword_count():
    from engine.job_changes import JobChangeDetector

    detector = JobChangeDetector()
    detector.load_baseline(_job_frame(["Director of Sales", "VP Sales", "VP of Marketing"]))
    changes = detector.detect_changes(_job_frame(["VP of Sales", "Chief Executive Officer", "Marketing Coordinator"]))
    assert [c["change_type"] for c in changes] == ["promotion", "promotion", "role_change"]


def test_job_changes_missing_values_are_not_reported_as_changes():
    from engine.job_changes import JobChangeDetector

    detector = JobChangeDetector()
    detector.load_baseline(_job_frame(["Data Analyst", None], ["Northwind Demo", None]))
    changes = detector.detect_changes(_job_frame([None, "Data Analyst"], [None, "Harbor Sample Co"]))
    assert changes == []
    assert detector.historical["person0@northwind.example"]["title"] == "Data Analyst"


def test_job_changes_uses_the_email_column_not_an_engine_column():
    from engine.job_changes import JobChangeDetector

    frame = pd.DataFrame({
        "email_category": ["valid"], "work_email": ["asha.verma@northwind.example"],
        "title_seniority": ["mid"], "job_title": ["Marketing Specialist"], "company_name": ["Northwind Demo"],
    })
    detector = JobChangeDetector()
    detector.load_baseline(frame)
    assert list(detector.historical) == ["asha.verma@northwind.example"]
    assert detector.historical["asha.verma@northwind.example"]["title"] == "Marketing Specialist"


# ---------------------------------------------------------------------------
# pipeline_attribution
# ---------------------------------------------------------------------------

def test_pipeline_attribution_recording_twice_does_not_double_count():
    from engine.pipeline_attribution import PipelineAttributor

    attributor = PipelineAttributor()
    for _ in range(2):
        attributor.record_opportunity("opp-1", "Northwind Demo", 1000, scores={"icp": 0.9}, signals=["web_visit"])
    for _ in range(2):
        attributor.update_stage("opp-1", "won")
    model = attributor.get_model_attribution()["icp"]
    assert model == {"total_pipeline": 1000, "total_deals": 1, "won_deals": 1, "revenue_won": 1000, "win_rate": 1.0}
    signal = attributor.get_signal_attribution()["web_visit"]
    assert signal == {"total_pipeline_influenced": 1000, "deals_influenced": 1}
    assert attributor.get_dashboard()["win_rate"] == 1.0


def test_pipeline_attribution_time_decay_uses_the_touchpoint_times():
    from engine.pipeline_attribution import PipelineAttributor

    attributor = PipelineAttributor()
    attributor.record_opportunity("opp-1", "Northwind Demo", 1000)
    attributor.record_touchpoint("opp-1", "email", "newsletter", timestamp="2026-01-01T09:00:00")
    attributor.record_touchpoint("opp-1", "demo", "webinar", timestamp="2026-01-08T09:00:00")
    result = attributor.get_multi_touch_attribution("opp-1", "time_decay")
    # one half-life (7 days) apart: the older touch gets half the weight of the newer one
    assert result["attribution"] == {"newsletter": 333.33, "webinar": 666.67}

    same_moment = PipelineAttributor()
    same_moment.record_opportunity("opp-2", "Northwind Demo", 900)
    for source in ("a", "b", "c"):
        same_moment.record_touchpoint("opp-2", "email", source, timestamp="2026-01-01T09:00:00")
    assert same_moment.get_multi_touch_attribution("opp-2", "time_decay")["attribution"] == {"a": 300, "b": 300, "c": 300}


# ---------------------------------------------------------------------------
# tombstone
# ---------------------------------------------------------------------------

def test_tombstone_ids_do_not_collide_for_records_with_the_same_start():
    from engine.tombstone import TombstoneManager

    manager = TombstoneManager()
    shared = {f"field_{i}": "same value" for i in range(12)}
    first = manager.archive({**shared, "email": "asha.verma@northwind.example"}, "duplicate")
    second = manager.archive({**shared, "email": "ben.okoro@northwind.example"}, "duplicate")
    assert first.id != second.id
    assert manager.recover(second.id)["email"] == "ben.okoro@northwind.example"
    assert len({manager.archive(dict(shared), "duplicate").id for _ in range(50)}) == 50


def test_tombstone_archives_rows_from_a_duplicate_index_and_keeps_missing_as_none():
    from engine.tombstone import TombstoneManager

    manager = TombstoneManager()
    df = pd.DataFrame({"email": ["a@northwind.example", None], "employees": [5, np.nan]}, index=[3, 3])
    assert manager.archive_dataframe_rows(df, [3, 99], "manual_archive", "deleted") == 2
    assert manager.records[1].original_data == {"email": None, "employees": None}
    json.dumps(manager.list_recent(), allow_nan=False)


# ---------------------------------------------------------------------------
# right_to_deletion
# ---------------------------------------------------------------------------

def test_right_to_deletion_request_ids_do_not_collide():
    from engine.right_to_deletion import RightToDeletionManager

    manager = RightToDeletionManager()
    first = manager.submit_request("customer_001", "asha.verma@northwind.example")
    second = manager.submit_request("customer_002", "ben.okoro@northwind.example")
    assert first["request_id"] != second["request_id"]
    assert manager.get_stats()["total_requests"] == 2
    assert manager.get_request(first["request_id"])["subject_id"] == "customer_001"


def test_right_to_deletion_does_not_claim_deletion_in_systems_it_never_touched():
    from engine.right_to_deletion import RightToDeletionManager

    manager = RightToDeletionManager()
    request = manager.submit_request("customer_001", "asha.verma@northwind.example")
    result = manager.process_request(request["request_id"])
    assert result["simulated"] is True and "note" in result
    for entry in result["results"]:
        assert entry["deleted"] is False
        assert entry["status"] == "not_connected"
        assert entry["records_removed"] == 0
        assert entry["simulated"] is True
    assert result["status"] != "completed"

    check = manager.verify_deletion(request["request_id"])
    assert check["fully_deleted"] is False
    assert check["simulated"] is True and "note" in check
    assert all(item["status"] == "not_connected" for item in check["verified_systems"])


def test_right_to_deletion_runs_a_real_handler_when_one_is_registered():
    from engine.right_to_deletion import RightToDeletionManager

    store = {"customer_001": {"email": "asha.verma@northwind.example"}}
    manager = RightToDeletionManager()
    manager.connected_systems = ["memory_store"]
    manager.register_handler(
        "memory_store",
        delete=lambda subject_id, email: 1 if store.pop(subject_id, None) else 0,
        verify=lambda subject_id, email: subject_id in store,
    )
    request = manager.submit_request("customer_001", "asha.verma@northwind.example")
    result = manager.process_request(request["request_id"])
    assert result["status"] == "completed"
    assert result["results"][0]["deleted"] is True and result["results"][0]["records_removed"] == 1
    assert result["simulated"] is False
    assert store == {}
    assert manager.verify_deletion(request["request_id"])["fully_deleted"] is True


# --- rollback ---------------------------------------------------------------

def test_rollback_before_after_compares_rows_by_index_label_after_a_drop():
    from engine.rollback import compute_before_after

    before = _people()
    after = before.drop(index=before.index[0])
    diff = compute_before_after(before, after)
    assert diff["row_change"] == -1
    assert diff["field_changes"] == 0
    assert diff["changed_columns"] == {}
    assert diff["rows_removed"] == 1

    edited = before.copy()
    edited.loc[edited.index[2], "title"] = "Lead Data Analyst"
    diff = compute_before_after(before, edited.drop(index=before.index[0]))
    assert diff["field_changes"] == 1
    assert diff["sample_changes"][0]["row"] == before.index[2]


def test_rollback_snapshot_restores_index_columns_and_types():
    from engine.rollback import Snapshot

    frame = pd.DataFrame({"email": ["asha@northwind.example", None], "employees": [12, 40]}, index=[5, 9])
    restored = Snapshot(frame, "load").restore()
    assert list(restored.index) == [5, 9]
    assert str(restored["employees"].dtype) == "int64"

    empty = pd.DataFrame({"email": pd.Series([], dtype=object)})
    assert list(Snapshot(empty, "load").restore().columns) == ["email"]


def test_rollback_one_undo_steps_back_one_operation_when_before_and_after_are_both_saved():
    from engine.rollback import RollbackManager

    manager = RollbackManager()
    start = _people()
    changed = start.assign(title="Changed")
    manager.save(start, "initial_load")
    manager.save(start, "before_normalize")
    manager.save(changed, "after_normalize")
    restored, info = manager.undo()
    assert list(restored["title"]) == list(start["title"])
    assert info["operation_undone"] == "after_normalize"
    assert manager.can_undo is False
    ids = [entry["id"] for entry in manager.get_history()]
    assert len(ids) == len(set(ids))


# --- profiling --------------------------------------------------------------

def test_profiling_reports_a_fully_empty_column_as_a_null_spike():
    from engine.profiling import detect_anomalies

    frame = pd.DataFrame({"employees": [np.nan] * 8, "notes": [None] * 8, "revenue": [1, 2, 3, 4, 5, 6, 7, 8]})
    spikes = {a["column"] for a in detect_anomalies(frame) if a["type"] == "null_spike"}
    assert spikes == {"employees", "notes"}


def test_profiling_empty_series_and_empty_frame_have_no_nan():
    from engine.profiling import profile_column, profile_dataframe

    json.dumps(profile_column(pd.Series([], dtype=float, name="employees")), allow_nan=False)
    json.dumps(profile_dataframe(pd.DataFrame({"employees": pd.Series([], dtype=float)})), allow_nan=False)
    json.dumps(profile_dataframe(pd.DataFrame(index=[0, 1])), allow_nan=False)


def test_profiling_patterns_run_on_text_columns():
    from engine.profiling import detect_data_patterns

    frame = pd.DataFrame({"phone": [f"+1 415 555 01{n:02d}" for n in range(12)]})
    found = {p["pattern"] for p in detect_data_patterns(frame)}
    assert {"high_cardinality", "phone_number_column"} <= found


# --- predictive_score and propensity ---------------------------------------

def _deals() -> pd.DataFrame:
    return pd.DataFrame({
        "customer_id": [101, 102, 103, 104, 105, 106, 107, 108],
        "closed_lost": [0, 0, 0, 0, 1, 1, 1, 1],
        "closed_won": [1, 1, 1, 1, 0, 0, 0, 0],
        "engagement": [90, 80, 85, 95, 10, 20, 15, 5],
        "segment": ["enterprise"] * 4 + ["small"] * 4,
    })


def test_predictive_score_does_not_pick_closed_lost_or_customer_id_as_the_outcome():
    from engine.predictive_score import PredictiveScorer

    scorer = PredictiveScorer()
    stats = scorer.train(_deals())
    assert stats["target_column"] == "closed_won"
    assert scorer.feature_weights["engagement"] > 0

    no_outcome = _deals().drop(columns=["closed_won"])
    assert "error" in PredictiveScorer().train(no_outcome)


def test_predictive_score_reads_text_outcomes():
    from engine.predictive_score import auto_score

    frame = _deals().drop(columns=["closed_won", "closed_lost"])
    frame["deal_result"] = ["Won"] * 4 + ["Lost"] * 4
    scored, summary = auto_score(frame, "deal_result")
    assert "error" not in summary
    assert scored["predictive_score"].iloc[:4].min() > scored["predictive_score"].iloc[4:].max()

    frame["deal_result"] = ["maybe"] * 8
    scored, summary = auto_score(frame, "deal_result")
    assert "error" in summary
    assert set(scored["predictive_tier"]) == {"unknown"}


def test_predictive_score_single_row_is_scored_against_the_training_range():
    from engine.predictive_score import PredictiveScorer

    scorer = PredictiveScorer()
    scorer.train(_deals(), "closed_won")
    strong = scorer.score(pd.DataFrame({"engagement": [95], "segment": ["enterprise"]}))
    weak = scorer.score(pd.DataFrame({"engagement": [5], "segment": ["small"]}))
    assert strong["predictive_score"].iloc[0] >= 90
    assert weak["predictive_score"].iloc[0] <= 10


def test_predictive_score_proxy_target_is_flagged_and_is_not_its_own_feature():
    from engine.predictive_score import PredictiveScorer

    frame = pd.DataFrame({
        "icp_score": [0.9, 0.8, 0.7, 0.6, 0.4, 0.3, 0.2, 0.1],
        "employees": [900, 800, 850, 700, 40, 30, 20, 10],
    })
    scorer = PredictiveScorer()
    stats = scorer.train(frame)
    assert stats["target_source"] == "proxy_score"
    assert stats["note"]
    assert "icp_score" not in scorer.feature_weights
    assert "employees" in scorer.feature_weights


def test_predictive_score_summary_has_no_nan_and_a_second_run_ignores_its_own_columns():
    from engine.predictive_score import auto_score

    one_row = pd.DataFrame({"icp_score": [0.9], "employees": [900]})
    _, summary = auto_score(one_row)
    json.dumps(summary, allow_nan=False, default=str)

    first, _ = auto_score(_deals(), "closed_won")
    second, summary = auto_score(first, "closed_won")
    assert "predictive_score" not in summary["model_info"]["features"]
    assert list(second.columns).count("predictive_score") == 1


def test_propensity_outcome_detection_and_clean_percentiles():
    from engine.propensity import PropensityModel, auto_propensity

    model = PropensityModel()
    stats = model.fit(_deals())
    assert stats["target_column"] == "closed_won"

    scored, summary = auto_propensity(_deals(), "closed_won")
    assert all(value == round(value, 1) for value in scored["propensity_percentile"])
    assert "propensity_score" not in auto_propensity(scored, "closed_won")[1]["model_info"]["signals"]
    json.dumps(summary, allow_nan=False, default=str)

    single = model.predict(pd.DataFrame({"engagement": [95], "segment": ["enterprise"]}))
    assert single["propensity_score"].iloc[0] >= 90


# --- probabilistic_match ----------------------------------------------------

def test_probabilistic_match_reports_each_pair_once():
    from engine.probabilistic_match import ProbabilisticMatcher

    frame = pd.DataFrame({
        "email": ["asha.verma@northwind.example", "asha.verma@northwind.example"],
        "first_name": ["Asha", "Asha"],
        "last_name": ["Verma", "Verma"],
    })
    matches = ProbabilisticMatcher().find_all_matches(frame)
    assert len(matches) == 1
    assert {matches[0]["record_a"], matches[0]["record_b"]} == {0, 1}


def test_probabilistic_match_one_shared_phone_is_not_a_definite_match():
    from engine.probabilistic_match import ProbabilisticMatcher

    matcher = ProbabilisticMatcher()
    pool = pd.DataFrame({"phone": ["+1 415 555 0101"], "first_name": [None], "email": [None]})
    found = matcher.find_matches({"phone": "+1 415 555 0101"}, pool)
    assert found[0]["classification"] == "possible_match"
    assert found[0]["score"] < matcher.config.match_threshold

    same_email = pd.DataFrame({"email": ["asha@northwind.example"]})
    assert matcher.find_matches({"email": "Asha@Northwind.example"}, same_email)[0]["classification"] == "definite_match"


def test_probabilistic_match_accepts_a_text_index_and_ignores_engine_columns():
    from engine.probabilistic_match import ProbabilisticMatcher

    matcher = ProbabilisticMatcher()
    pool = pd.DataFrame(
        {"email_category": ["valid", "valid"], "full_name": ["Asha Verma", "Ben Okoro"]},
        index=["row-a", "row-b"],
    )
    found = matcher.find_matches({"email_category": "valid", "full_name": "Asha Verma"}, pool)
    assert [m["index"] for m in found] == ["row-a"]
    assert "email" not in found[0]["breakdown"]
    assert matcher.find_all_matches(pool) == []


# --- named_routing ----------------------------------------------------------

def test_named_routing_domain_match_uses_the_account_domain():
    from engine.named_routing import NamedAccountRouter

    router = NamedAccountRouter()
    router.assign_account("Northwind Demo", "rep_1", domain="northwind.example")
    router.assign_account("Harbor Sample Co", "rep_2")

    by_domain = router.route_lead({"company": "NW Holdings", "domain": "Northwind.Example"})
    assert (by_domain["routed"], by_domain["method"], by_domain["rep_id"]) == (True, "domain_match", "rep_1")

    by_name = router.route_lead({"email": "ben@harborsample.example"})
    assert (by_name["routed"], by_name["method"], by_name["rep_id"]) == (True, "domain_match", "rep_2")

    assert router.route_lead({"domain": "harbor.example"})["routed"] is False


def test_named_routing_missing_company_or_domain_does_not_crash():
    from engine.named_routing import NamedAccountRouter

    router = NamedAccountRouter()
    router.assign_account("Northwind Demo", "rep_1")
    assert router.route_lead({"company": None, "domain": None})["routed"] is False
    assert router.route_lead({"company": float("nan")})["routed"] is False
    assert router.route_lead({"company": " northwind demo "})["routed"] is True
    assert router.bulk_assign([{"account_name": None, "rep_id": "rep_1"}])["assigned"] == 0


# --- weighted_distribution --------------------------------------------------

def test_weighted_distribution_acceptance_rate_comes_from_recorded_responses():
    from engine.weighted_distribution import WeightedDistributor

    distributor = WeightedDistributor()
    distributor.add_rep("rep_1", "Asha Verma")
    distributor.assign_lead({"email": "lead@northwind.example"})
    distributor.assign_lead({"email": "lead2@northwind.example"})
    assert distributor.get_rep_stats("rep_1")["acceptance_rate"] is None
    distributor.record_response("rep_1", True)
    distributor.record_response("rep_1", False)
    stats = distributor.get_rep_stats("rep_1")
    assert stats["acceptance_rate"] == 0.5
    assert stats["stats"] == {"assigned": 2, "accepted": 1, "rejected": 1}


def test_weighted_distribution_zero_weights_do_not_divide_by_zero():
    from engine.weighted_distribution import WeightedDistributor

    distributor = WeightedDistributor()
    distributor.add_rep("rep_1", "Asha Verma", weight=0)
    distributor.add_rep("rep_2", "Ben Okoro", weight=0)
    assert "error" in distributor.get_distribution_preview(10)
    assert "error" in distributor.assign_lead({})

    distributor.update_weight("rep_2", 2)
    assert {distributor.assign_lead({})["rep_id"] for _ in range(20)} == {"rep_2"}
    preview = distributor.get_distribution_preview(10)
    assert preview["Ben Okoro"]["expected_leads"] == 10
    assert preview["Asha Verma"]["expected_leads"] == 0


def test_weighted_distribution_daily_counts_reset_on_a_new_day():
    from datetime import date

    from engine.weighted_distribution import WeightedDistributor

    distributor = WeightedDistributor()
    distributor.add_rep("rep_1", "Asha Verma", max_daily=1)
    assert "error" not in distributor.assign_lead({})
    assert "error" in distributor.assign_lead({})
    distributor._counts_date = date.today() - timedelta(days=1)
    assert "error" not in distributor.assign_lead({})
    assert distributor.reps["rep_1"]["today_assigned"] == 1
    assert distributor.reps["rep_1"]["total_assigned"] == 2


# --- spam_trap and inactive_detection --------------------------------------

def test_spam_trap_numeric_and_long_name_mailboxes_are_not_high_risk():
    from engine.spam_trap import detect_spam_traps, filter_spam_traps

    frame = pd.DataFrame({"email": [
        "4155550142@mail.example",
        "alexandriamontgomerysmith@northwind.example",
        "trap1@northwind.example",
        "asha.verma@northwind.example",
    ]})
    result, report = detect_spam_traps(frame)
    assert list(result["spam_trap_risk"])[:2].count("high") == 0
    assert result["spam_trap_risk"].iloc[2] == "high"
    assert report["recommended_removes"] == 1
    kept, _ = filter_spam_traps(frame)
    assert list(kept["email"]) == [frame["email"][0], frame["email"][1], frame["email"][3]]


def test_spam_trap_reads_the_email_column_not_an_engine_column():
    from engine.spam_trap import detect_spam_traps

    frame = pd.DataFrame({"email_category": ["valid", "valid"],
                          "email": ["abuse@northwind.example", None]})
    result, report = detect_spam_traps(frame)
    assert list(result["spam_trap_risk"]) == ["high", "none"]
    assert report["email_column"] == "email"


def test_spam_trap_and_inactive_filters_without_an_email_column_report_an_error():
    from engine.inactive_detection import filter_inactive
    from engine.spam_trap import filter_spam_traps

    frame = pd.DataFrame({"company": ["Northwind Demo", "Harbor Sample Co"]})
    for filter_rows in (filter_spam_traps, filter_inactive):
        kept, report = filter_rows(frame)
        assert len(kept) == 2
        assert report["removed"] == 0
        assert report["error"]


def test_spam_trap_and_inactive_filters_with_an_unknown_level_remove_nothing():
    from engine.inactive_detection import filter_inactive
    from engine.spam_trap import filter_spam_traps

    frame = pd.DataFrame({"email": ["abuse@northwind.example", "asha@northwind.example", "not-an-email"]})
    for filter_rows in (filter_spam_traps, filter_inactive):
        kept, report = filter_rows(frame, "hgih")
        assert len(kept) == 3
        assert report["error"]


def test_inactive_detection_reads_timezone_aware_dates():
    from engine.inactive_detection import detect_inactive_emails

    old = (datetime.now() - timedelta(days=500)).strftime("%Y-%m-%dT%H:%M:%SZ")
    recent = (datetime.now() - timedelta(days=5)).strftime("%Y-%m-%dT%H:%M:%S+05:30")
    frame = pd.DataFrame({
        "email": ["asha@northwind.example", "ben@northwind.example", "4155550142@mail.example"],
        "last_activity": [old, recent, recent],
    })
    result, report = detect_inactive_emails(frame)
    assert list(result["email_activity_risk"]) == ["high", "active", "active"]
    assert "days" in result["inactivity_reason"].iloc[0]
    assert report["high_risk_count"] == 1


def test_inactive_detection_reads_float_bounce_flags_and_skips_missing_emails():
    from engine.inactive_detection import detect_inactive_emails

    frame = pd.DataFrame({
        "email": ["asha@northwind.example", "ben@northwind.example", None],
        "hard_bounce": [1.0, 0.0, 1.0],
    })
    result, _ = detect_inactive_emails(frame)
    assert list(result["email_activity_risk"]) == ["high", "active", "unknown"]


# --- recommendations --------------------------------------------------------

def _quality_frame() -> pd.DataFrame:
    count = 12
    return pd.DataFrame({
        "email": [f"person{n}@northwind.example" for n in range(count)],
        "email_category": ["valid"] * count,
        "phone_valid": [True] * count,
        "title_confidence": [0.9] * count,
        "candidate_id": list(range(1000, 1000 + count)),
        "domain": ["northwind.example"] * count,
    })


def test_recommendations_do_not_treat_engine_columns_as_email_or_id_columns():
    from engine.recommendations import generate_recommendations

    recs = generate_recommendations(_quality_frame())
    flagged = {(r["category"], r.get("field")) for r in recs}
    for column in ("email_category", "phone_valid", "title_confidence"):
        assert ("uniqueness", column) not in flagged
        assert ("validity", column) not in flagged
        assert ("relevance", column) not in flagged


def test_recommendations_integer_column_with_date_in_its_name_is_not_a_date():
    from engine.recommendations import generate_recommendations

    recs = generate_recommendations(_quality_frame())
    assert [r for r in recs if r["category"] == "freshness"] == []


def test_recommendations_timezone_aware_dates_do_not_crash():
    from engine.recommendations import generate_recommendations

    frame = _quality_frame()
    frame["updated_at"] = ["2024-01-05T10:00:00Z"] * 6 + ["2024-02-01T08:30:00+05:30"] * 6
    fresh = [r for r in generate_recommendations(frame) if r["category"] == "freshness"]
    assert [r["field"] for r in fresh] == ["updated_at"]
    json.dumps(fresh, allow_nan=False)


def test_recommendations_whitespace_check_runs_on_text_columns():
    from engine.recommendations import generate_recommendations

    frame = _quality_frame()
    frame["company"] = ["Northwind Demo "] * 12
    frame["industry"] = ["Software"] * 12
    frame["employees"] = [50] * 12
    recs = generate_recommendations(frame)
    assert any(r["category"] == "consistency" and r.get("field") == "company" for r in recs)


# --- org_chart --------------------------------------------------------------

def test_org_chart_report_added_before_the_manager_is_linked():
    from engine.org_chart import OrgChartManager

    chart = OrgChartManager()
    chart.add_person("p2", "Ben Okoro", "Director of Sales", "Northwind Demo", reports_to="p1")
    chart.add_person("p1", "Dara Novak", "Chief Executive Officer", "Northwind Demo")
    assert [p["person_id"] for p in chart.get_direct_reports("p1")] == ["p2"]
    tree = chart.get_org_tree("Northwind Demo")
    assert [t["person_id"] for t in tree["trees"]] == ["p1"]
    assert [r["person_id"] for r in tree["trees"][0]["reports"]] == ["p2"]


def test_org_chart_re_adding_a_person_keeps_reports_and_roots():
    from engine.org_chart import OrgChartManager

    chart = OrgChartManager()
    chart.add_person("p1", "Dara Novak", "Chief Executive Officer", "Northwind Demo")
    chart.add_person("p2", "Ben Okoro", "Director of Sales", "Northwind Demo", reports_to="p1")
    chart.add_person("p1", "Dara Novak", "Chief Executive", "Northwind Demo")
    assert [p["person_id"] for p in chart.get_direct_reports("p1")] == ["p2"]
    assert chart.companies["Northwind Demo"]["roots"] == ["p1"]
    assert len(chart.get_org_tree("Northwind Demo")["trees"]) == 1


def test_org_chart_decision_makers_use_whole_words_and_survive_missing_titles():
    from engine.org_chart import OrgChartManager

    chart = OrgChartManager()
    chart.add_person("p1", "Dara Novak", "Chief Executive Officer", "Northwind Demo")
    chart.add_person("p2", "Ben Okoro", "Director of Sales", "Northwind Demo")
    chart.add_person("p3", "Chen Li", "Project Coordinator", "Northwind Demo")
    chart.add_person("p4", "Asha Verma", None, "Northwind Demo", department=None)
    makers = chart.find_decision_makers("Northwind Demo")
    assert [m["name"] for m in makers] == ["Dara Novak"]
    assert "Unknown" in chart.get_department_structure("Northwind Demo")["departments"]


# --- visitor_tracking -------------------------------------------------------

def test_visitor_tracking_counts_filtered_bots():
    from engine.visitor_tracking import VisitorTracker

    tracker = VisitorTracker()
    assert tracker.track_visit("192.0.2.10", "/", user_agent="ExampleBot/1.0 crawler")["tracked"] is False
    assert tracker.track_visit("192.0.2.10", "/", user_agent="Browser/1.0")["tracked"] is True
    assert tracker.track_visit(None, "/", user_agent=None)["tracked"] is True
    assert tracker.get_dashboard()["bots_filtered"] == 1


def test_visitor_tracking_pages_per_visit_groups_page_views_into_sessions():
    from engine.visitor_tracking import VisitorTracker

    tracker = VisitorTracker()
    for minute, page in enumerate(["/", "/plans", "/contact"]):
        tracker.track_visit("192.0.2.10", page, visitor_id="v1", timestamp=f"2026-03-02T10:0{minute}:00")
    tracker.track_visit("192.0.2.10", "/", visitor_id="v1", timestamp="2026-03-03T09:00:00")
    frequency = tracker.get_visit_frequency()["Northwind Demo"]
    assert frequency["sessions"] == 2
    assert frequency["avg_pages_per_visit"] == 2.0
    assert frequency["unique_days"] == 2


def test_visitor_tracking_matches_ranges_by_cidr_and_marks_the_sample_table():
    from engine.visitor_tracking import VisitorTracker

    tracker = VisitorTracker()
    tracker.add_ip_range("192.0.2.128/25", "Pinecrest Demo", "Education")
    custom = tracker.track_visit("192.0.2.200", "/")
    assert custom["company"]["company"] == "Pinecrest Demo"
    assert custom["simulated"] is False
    sample = tracker.track_visit("192.0.2.10", "/")
    assert sample["company"]["company"] == "Northwind Demo"
    assert sample["simulated"] is True
    assert sample["note"]
    assert tracker.track_visit("192.0.20.5", "/")["company"] is None
    assert tracker.track_visit("18.5.6.7", "/")["company"] is None
    assert tracker.track_visit("not an ip", "/")["company"] is None

    tracker.add_target_account("pinecrest demo")
    assert tracker.track_visit("192.0.2.201", "/plans")["visit"]["is_target_account"] is True


# --- segment ----------------------------------------------------------------

def _segment_frame() -> pd.DataFrame:
    return pd.DataFrame({
        "title": [None, "Director of Sales", 5, "Data Analyst"],
        "employees": [10, 250, np.nan, 40],
        "tier": ["Tier A", "tier b", None, "Tier C"],
    })


def test_segment_conditions_survive_missing_values_and_bad_input():
    from engine.segment import evaluate_segment, segment_summary

    frame = _segment_frame()
    bad_conditions = [
        {"field": "title", "operator": "contains", "value": None},
        {"field": "title", "operator": "contains", "value": ["x"]},
        {"field": "employees", "operator": "between", "value": "10"},
        {"field": "title", "operator": "regex", "value": "("},
        {"field": "title", "operator": "equalz", "value": "x"},
        {"field": "no_such_column", "operator": "equals", "value": "x"},
    ]
    for condition in bad_conditions:
        config = {"name": "bad", "logic": "and", "conditions": [condition]}
        assert len(evaluate_segment(frame, config)) == 0
        assert segment_summary(frame, config)["errors"]

    by_list = {"conditions": [{"field": "tier", "operator": "in_list", "value": ["Tier A", "Tier B"]}]}
    assert list(evaluate_segment(frame, by_list).index) == [0, 1]
    by_text = {"conditions": [{"field": "title", "operator": "contains", "value": "analyst"}]}
    assert list(evaluate_segment(frame, by_text).index) == [3]
    by_number = {"conditions": [{"field": "employees", "operator": "greater_than", "value": "30"}]}
    assert list(evaluate_segment(frame, by_number).index) == [1, 3]
    assert segment_summary(frame, by_number)["errors"] == []
    # a number given where text is expected is read as text, it does not crash
    number_as_text = {"conditions": [{"field": "title", "operator": "contains", "value": 5}]}
    assert list(evaluate_segment(frame, number_as_text).index) == [2]
    # a flag column of 0 and 1 can be compared with True
    flags = pd.DataFrame({"gdpr_flag": [1, 0, None]})
    flagged = {"conditions": [{"field": "gdpr_flag", "operator": "equals", "value": True}]}
    assert list(evaluate_segment(flags, flagged).index) == [0]


def test_segment_unknown_logic_matches_nothing_and_logic_ignores_case():
    from engine.segment import evaluate_segment, segment_summary

    frame = _segment_frame()
    conditions = [
        {"field": "employees", "operator": "greater_than", "value": 30},
        {"field": "tier", "operator": "equals", "value": "tier c"},
    ]
    assert list(evaluate_segment(frame, {"logic": "AND", "conditions": conditions}).index) == [3]
    assert list(evaluate_segment(frame, {"logic": "or", "conditions": conditions}).index) == [1, 3]
    assert len(evaluate_segment(frame, {"logic": "xor", "conditions": conditions})) == 0
    assert segment_summary(frame, {"logic": "xor", "conditions": conditions})["errors"]


def test_segment_summary_has_no_nan():
    from engine.segment import segment_summary

    frame = pd.DataFrame({"employees": [np.nan, np.nan], "tier": ["Tier A", "Tier A"]})
    summary = segment_summary(frame, {"conditions": [{"field": "tier", "operator": "equals", "value": "Tier A"}]})
    assert summary["matched_records"] == 2
    json.dumps(summary, allow_nan=False)


# --- sandbox ----------------------------------------------------------------

def test_sandbox_operation_returning_a_non_dataframe_leaves_the_sandbox_intact():
    from engine.sandbox import Sandbox

    sandbox = Sandbox(_people())
    assert sandbox.apply_operation("returns nothing", lambda df: None)["status"] == "error"
    assert sandbox.apply_operation("returns a tuple", lambda df: ("text", {}))["status"] == "error"

    def breaks_half_way(df):
        df["half_done"] = 1
        raise RuntimeError("stopped")

    assert sandbox.apply_operation("breaks", breaks_half_way)["status"] == "error"
    assert isinstance(sandbox.current, pd.DataFrame)
    assert "half_done" not in sandbox.current.columns
    assert len(sandbox.current) == len(_people())

    done = sandbox.apply_operation("drop a row", lambda df: (df.iloc[1:], {"dropped": 1}))
    assert (done["status"], done["rows_after"], done["extra"]) == ("success", len(_people()) - 1, {"dropped": 1})
    assert sandbox.get_summary()["operations_count"] == 1


def test_sandbox_ids_are_unique():
    from engine.sandbox import SandboxManager

    manager = SandboxManager()
    ids = {manager.create(_people(), "same name") for _ in range(50)}
    assert len(ids) == 50


# --- report -----------------------------------------------------------------

def test_report_scoring_summary_accepts_an_empty_frame():
    from engine.report import render_scoring_summary

    empty = pd.DataFrame({"tier": pd.Series([], dtype=object), "composite": pd.Series([], dtype=float),
                          "completeness": pd.Series([], dtype=float)})
    render_scoring_summary(empty)
    render_scoring_summary(pd.DataFrame({"tier": ["AI-Ready"], "composite": [np.nan], "completeness": [np.nan]}))


# --- lsh --------------------------------------------------------------------

def _lsh_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "email": ["asha.verma@northwind.example", "asha.verma@northwind.example", "chen.li@harbor.example"],
            "full_name": ["Asha Verma", "Asha Verma", "Chen Li"],
            "company": ["Northwind Demo", "Northwind Demo", None],
            "email_category": ["valid", "valid", "valid"],
        },
        index=["row-a", "row-b", "row-c"],
    )


def test_lsh_index_accepts_a_text_index_and_indexing_twice_does_not_duplicate():
    from engine.lsh import LSHIndex

    index = LSHIndex()
    first = index.index_dataframe(_lsh_frame())
    assert first["indexed_records"] == 3
    assert "email_category" not in first["fields_used"]
    pairs = index.find_all_candidate_pairs()
    assert [(a, b) for a, b, _ in pairs] == [("row-a", "row-b")]

    index.index_dataframe(_lsh_frame())
    assert index.get_stats()["indexed_records"] == 3
    assert len(index.find_all_candidate_pairs()) == 1
    assert all(len(ids) == len(set(ids)) for band in index.buckets for ids in band.values())


def test_lsh_search_results_have_no_nan():
    from engine.lsh import LSHIndex

    index = LSHIndex()
    index.index_dataframe(_lsh_frame())
    results = index.find_similar("chen.li@harbor.example chen li")
    assert results[0]["record_id"] == "row-c"
    assert results[0]["data"]["company"] is None
    json.dumps(results, allow_nan=False)
    assert index.find_similar(None) == []


# --- industry_classification ------------------------------------------------

def test_industry_classification_matches_whole_words_only():
    from engine.industry_classification import classify_industry

    for label in ("Airlines", "Entertainment", "Training", "Retail Chains"):
        assert classify_industry(label)["name"] != "Artificial Intelligence"
    assert classify_industry("Machine tools")["name"] != "Machine Learning"
    assert classify_industry("Estate planning")["name"] != "Real Estate"
    assert classify_industry("AI")["name"] == "Artificial Intelligence"
    assert classify_industry("Generative AI platform")["name"] == "Artificial Intelligence"
    assert classify_industry("Machine Learning")["name"] == "Machine Learning"
    assert classify_industry("Banking")["name"] == "Banking"
    assert classify_industry("Telecommunications")["name"] == "Telecommunications"
    assert classify_industry("Pharmaceuticals")["name"] == "Pharmaceuticals"
    assert classify_industry(None)["name"] == "Unknown"
    assert classify_industry(float("nan"))["confidence"] == 0.0


def test_industry_classification_uses_the_2022_naics_codes():
    from engine.industry_classification import classify_industries_in_df, classify_industry, get_naics_sector

    assert classify_industry("Software")["naics"] == "5132"
    assert classify_industry("Retail")["naics"] == "4552"
    online = classify_industry("Ecommerce")
    assert online["naics"] == ""
    assert online["naics_note"]
    assert get_naics_sector("5132") == "Information"
    assert get_naics_sector(None) == "Unknown"

    frame = pd.DataFrame({"Industry": ["Software", None, "Airlines"]})
    result, report = classify_industries_in_df(frame)
    assert list(result["naics_code"]) == ["5132", "", ""]
    assert report["classified_count"] == 1
    again, _ = classify_industries_in_df(result)
    assert list(again["naics_code"]) == ["5132", "", ""]


# --- gender -----------------------------------------------------------------

def test_gender_names_outside_the_list_are_unknown_not_guessed_from_the_last_letter():
    from engine.gender import add_gender_column, detect_gender

    for name in ("Mustafa", "Luca", "Allison", "Akira"):
        assert detect_gender(name) == {"gender": "unknown", "confidence": 0.0, "method": "none"}
    assert detect_gender("James")["gender"] == "male"
    assert detect_gender("James")["method"] == "name_list"
    guess = detect_gender("Mustafa", guess_from_suffix=True)
    assert (guess["gender"], guess["method"]) == ("female", "suffix_guess")
    assert guess["confidence"] < 0.85

    frame = pd.DataFrame({"First_Name": ["James", None, "Luca", 7]})
    assert list(add_gender_column(frame)["gender_detected"]) == ["male", "unknown", "unknown", "unknown"]


# --- webhooks ---------------------------------------------------------------

def test_webhooks_do_not_report_delivery_and_log_a_real_signature():
    import hashlib
    import hmac

    from engine.webhooks import WebhookManager

    manager = WebhookManager()
    hook = manager.register("crm sync", "https://hooks.northwind.example/in", ["record.created"], secret="s3cret")
    deliveries = manager.dispatch_event("record.created", {"email": "asha@northwind.example"})
    assert len(deliveries) == 1
    delivery = deliveries[0]
    assert delivery["status"] == "simulated_not_sent"
    assert delivery["simulated"] is True
    assert delivery["note"]
    expected = hmac.new(b"s3cret", delivery["body"].encode(), hashlib.sha256).hexdigest()
    assert delivery["signature"] == expected
    assert json.loads(delivery["body"])["payload"] == {"email": "asha@northwind.example"}
    assert hook.last_status == "simulated_not_sent"
    assert manager.get_stats()["simulated"] is True
    assert manager.get_event_log()[-1]["simulated"] is True
    json.dumps(deliveries)


def test_webhooks_ids_are_unique_and_bad_input_does_not_crash():
    from engine.webhooks import WebhookManager

    manager = WebhookManager()
    ids = {manager.register("same name", "https://hooks.northwind.example/in", ["*"]).id for _ in range(50)}
    assert len(ids) == 50
    assert len(manager.dispatch_event("record.updated", None)) == 50
    typo = manager.register("typo", "https://hooks.northwind.example/in", ["record.creatd"])
    assert typo.to_dict()["unknown_events"] == ["record.creatd"]
    assert manager.register("no events", "https://hooks.northwind.example/in", None).events == []


# --- signal_scoring ---------------------------------------------------------

def test_signal_scoring_applies_recency_decay():
    from engine.signal_scoring import SignalScorer

    scorer = SignalScorer()
    scorer.record_signal("Northwind Demo", "demo_request")
    assert scorer.score_account("Northwind Demo")["score"] == 25.0

    month_old = (datetime.now() - timedelta(days=30)).isoformat()
    scorer.record_signal("Harbor Sample Co", "demo_request", timestamp=month_old)
    aged = scorer.score_account("Harbor Sample Co")
    assert aged["score"] == 12.5
    assert aged["half_life_days"] == 30
    assert scorer.score_account("Harbor Sample Co", half_life_days=None)["score"] == 25.0


def test_signal_scoring_surge_respects_the_lookback_window():
    from engine.signal_scoring import SignalScorer

    scorer = SignalScorer()
    ten_days_ago = (datetime.now() - timedelta(days=10)).isoformat()
    for _ in range(3):
        scorer.record_signal("Northwind Demo", "website_visit", timestamp=ten_days_ago)
    assert scorer.get_surge_accounts(lookback_hours=168) == []
    surge = scorer.get_surge_accounts(lookback_hours=24 * 30)
    assert [(s["account"], s["signal_count"]) for s in surge] == [("Northwind Demo", 3)]
    assert scorer.record_signal("Northwind Demo", "website_visit", strength=None)["strength"] == 1.0


# --- scheduler --------------------------------------------------------------

def test_scheduler_ids_are_unique_for_the_same_name():
    from engine.scheduler import ScheduleConfig

    ids = {ScheduleConfig("nightly refresh").id for _ in range(50)}
    assert len(ids) == 50


def test_scheduler_reports_an_unknown_interval_and_that_nothing_runs_on_its_own():
    from engine.scheduler import SchedulerManager

    manager = SchedulerManager()
    schedule = manager.add_schedule("refresh", "fortnightly").to_dict()
    assert schedule["interval"] == "fortnightly"
    assert schedule["interval_used"] == "daily"
    assert "fortnightly" in schedule["interval_note"]
    assert manager.add_schedule("refresh", "weekly").to_dict()["interval_note"] == ""
    assert manager.get_stats()["runs_automatically"] is False


def test_signal_scoring_bundle_bonus_is_added_to_the_score():
    from engine.signal_scoring import SignalScorer

    scorer = SignalScorer()
    scorer.record_signal("Northwind Demo", "demo_request")
    scorer.record_signal("Northwind Demo", "form_submit")
    assert scorer.score_account("Northwind Demo")["score"] == 45.0
    scorer.create_signal_bundle("b1", "Ready to talk", ["demo_request", "form_submit"], min_count=2, bonus_score=20)
    scored = scorer.score_account("Northwind Demo")
    assert scored["score"] == 65.0
    assert scored["bundle_bonus"] == 20.0
    assert [b["bundle"] for b in scored["bundles_matched"]] == ["Ready to talk"]


# --- prompt_manager ---------------------------------------------------------

def test_prompt_manager_creating_an_existing_prompt_keeps_its_versions():
    from engine.prompt_manager import PromptManager

    manager = PromptManager()
    before = manager.get_prompt("title_classification").to_dict()["total_versions"]
    again = manager.create_prompt("title_classification", "Sort job titles")
    assert again.to_dict()["total_versions"] == before
    again.add_version("Sort this title: {title}")
    assert manager.get_prompt("title_classification").to_dict()["total_versions"] == before + 1

    rendered = manager.render_prompt("title_classification", None)
    assert rendered["rendered"] == "Sort this title: "
    assert manager.render_prompt("title_classification", {"title": None})["rendered"] == "Sort this title: "


# --- lookup, tech_change_detection, rbac, sync_health -----------------------

def test_lookup_tables_accept_padded_values_and_non_text_column_names():
    from engine.lookup import LookupManager

    manager = LookupManager()
    frame = pd.DataFrame({0: [1, 2, 3], "Country": [" USA ", None, "Freedonia"], "Industry": ["saas", "Mfg", None]})
    result, applied = manager.apply_all_defaults(frame)
    assert applied == ["country:Country", "industry:Industry"]
    assert result["Country"].tolist()[0] == "US"
    assert pd.isna(result["Country"].tolist()[1])
    assert result["Country"].tolist()[2] == "Freedonia"
    assert result["Industry"].tolist()[:2] == ["Software as a Service", "Manufacturing"]
    assert manager.get_table("country").lookup(" usa ") == "US"
    assert manager.get_table("country").lookup(None) is None


def test_tech_change_detection_survives_missing_names_and_orders_changes():
    from engine.tech_change_detection import TechChangeDetector

    detector = TechChangeDetector()
    detector.watch_technology(None)
    detector.record_snapshot("Northwind Demo", ["Alpha CRM", None, " alpha crm "])
    result = detector.record_snapshot("Northwind Demo", ["Zeta Mail", "Beta Chat"])
    assert [(c["technology"], c["change_type"]) for c in result["changes"]] == [
        ("beta chat", "adopted"), ("zeta mail", "adopted"), ("alpha crm", "dropped"),
    ]
    assert detector.record_snapshot("Harbor Sample Co", None)["technologies_count"] == 0
    assert detector.get_adopters(None) == []


def test_rbac_a_single_text_permission_or_role_is_one_name_not_letters():
    from engine.rbac import RBACManager

    manager = RBACManager()
    manager.create_role("label_reader", "readonly_labels")
    manager.create_user("u1", "Asha Verma", "asha@northwind.example", "label_reader")
    assert manager.check_permission("u1", "read") is False
    assert manager.check_permission("u1", "readonly_labels") is True
    manager.create_user("u2", "Ben Okoro", "ben@northwind.example", "analyst")
    assert manager.check_permission("u2", "export") is True
    assert manager.list_users()[1]["roles"] == ["analyst"]


def test_sync_health_counts_survive_missing_numbers():
    from engine.sync_health import SyncHealthMonitor

    monitor = SyncHealthMonitor()
    monitor.record_sync("csv", "inbound", None, errors=None)
    monitor.record_sync("csv", "inbound", "25", errors="2")
    dashboard = monitor.get_dashboard()
    assert dashboard["total_records_synced"] == 25
    assert dashboard["total_errors"] == 2
    assert dashboard["source_details"]["csv"]["status"] == "degraded"
