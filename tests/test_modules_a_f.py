"""Regression tests for the modules whose names start with a to f.

Each test pins one audited bug. All data is made up: people like "Asha Verma",
companies like "Northwind Demo", domains ending in .example and US numbers of
the form +1 415 555 01xx. A few tests need a domain the code treats in a
special way (a throwaway mailbox domain, a free mail provider, a country-code
suffix such as .co.in), so those addresses cannot end in .example. Nothing
here touches the network.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest


# ---------------------------------------------------------------------------
# bulk_ops (audit items 5, 28, 44)
# ---------------------------------------------------------------------------

def _people() -> pd.DataFrame:
    return pd.DataFrame({
        "first_name": ["Asha", "Ravi", "Meera"],
        "email": ["asha@northwind.example", "ravi@northwind.example", "meera@contoso.example"],
        "status": ["active", "inactive", "active"],
        "employees": [120, 45, 900],
    })


def test_bulk_clear_missing_field_changes_nothing():
    from engine.bulk_ops import bulk_clear

    df = _people()
    out, affected = bulk_clear(df, ["email"], {"field": "statu", "operator": "equals", "value": "inactive"})
    assert affected == 0
    assert out["email"].tolist() == df["email"].tolist()
    assert "statu" in out.attrs["bulk_error"]


def test_bulk_update_unknown_operator_changes_nothing():
    from engine.bulk_ops import bulk_update, condition_error

    df = _people()
    condition = {"field": "status", "operator": "is", "value": "inactive"}
    out, affected = bulk_update(df, "status", "archived", condition)
    assert affected == 0
    assert out["status"].tolist() == df["status"].tolist()
    assert "operator" in condition_error(df, condition)
    assert condition_error(df, {"field": "status", "operator": "equals", "value": "x"}) is None


def test_bulk_update_bad_number_in_condition_changes_nothing():
    from engine.bulk_ops import bulk_update

    df = _people()
    out, affected = bulk_update(df, "status", "big", {"field": "employees", "operator": "greater_than", "value": "many"})
    assert affected == 0
    assert out.attrs["bulk_error"]


def test_bulk_update_clears_old_error_after_a_good_run():
    from engine.bulk_ops import bulk_update

    df = _people()
    bad, _ = bulk_update(df, "status", "x", {"field": "nope", "operator": "equals", "value": "1"})
    good, affected = bulk_update(bad, "status", "archived", {"field": "status", "operator": "equals", "value": "inactive"})
    assert affected == 1
    assert "bulk_error" not in good.attrs


def test_conditional_fill_missing_condition_field_fills_nothing():
    from engine.bulk_ops import conditional_fill

    df = pd.DataFrame({"country": [None, None], "city": ["Pune", "Austin"]})
    out, affected = conditional_fill(df, "country", [{"condition": {"field": "cty", "operator": "equals", "value": "Pune"}, "value": "IN"}])
    assert affected == 0
    assert out["country"].isna().all()


def test_bulk_condition_missing_value_is_not_equal_to_text_nan():
    from engine.bulk_ops import bulk_update

    df = pd.DataFrame({"score": [1.0, None, 3.0], "note": ["a", "b", "c"]})
    out, affected = bulk_update(df, "note", "hit", {"field": "score", "operator": "equals", "value": "nan"})
    assert affected == 0


def test_bulk_condition_contains_is_plain_text_not_regex():
    from engine.bulk_ops import bulk_update

    df = pd.DataFrame({"company": ["Northwind (Demo)", "Contoso Demo"], "flag": ["", ""]})
    out, affected = bulk_update(df, "flag", "y", {"field": "company", "operator": "contains", "value": "("})
    assert affected == 1
    assert out["flag"].tolist() == ["y", ""]


def test_bulk_update_text_into_number_column_does_not_crash():
    from engine.bulk_ops import bulk_update

    df = _people()
    out, affected = bulk_update(df, "employees", "unknown", {"field": "status", "operator": "equals", "value": "inactive"})
    assert affected == 1
    assert out["employees"].tolist() == [120, "unknown", 900]


def test_bulk_transform_on_number_column_does_not_crash():
    from engine.bulk_ops import bulk_transform

    df = _people()
    out, affected = bulk_transform(df, "employees", "prefix", {"text": "n="})
    assert affected == 3
    assert out["employees"].tolist() == ["n=120", "n=45", "n=900"]


def test_bulk_transform_extract_numbers_keeps_decimal_and_sign():
    from engine.bulk_ops import bulk_transform

    df = pd.DataFrame({"amount": ["$1,234.50", "-5", "(415) 555-0123", None]})
    out, _ = bulk_transform(df, "amount", "extract_numbers")
    assert out["amount"].tolist()[:3] == ["1234.50", "-5", "4155550123"]
    assert pd.isna(out["amount"].iloc[3])


def test_bulk_transform_unknown_operation_reports_error():
    from engine.bulk_ops import bulk_transform

    df = _people()
    out, affected = bulk_transform(df, "status", "remove_duplicates")
    assert affected == 0
    assert "remove_duplicates" in out.attrs["bulk_error"]
    assert out["status"].tolist() == df["status"].tolist()


def test_bulk_split_keeps_blank_and_literal_delimiter_and_remainder():
    from engine.bulk_ops import bulk_split

    df = pd.DataFrame({"name": ["Mary Ann Smith", None, "Asha Verma"]}, dtype=object)
    out, affected = bulk_split(df, "name", " ", ["first", "last"])
    assert affected == 2
    assert out["first"].tolist()[0] == "Mary"
    assert out["last"].tolist()[0] == "Ann Smith"
    assert pd.isna(out["first"].iloc[1]) and pd.isna(out["last"].iloc[1])

    piped = pd.DataFrame({"tags": ["red apple | green pear"]})
    out, _ = bulk_split(piped, "tags", " | ")
    assert out["tags_part_1"].iloc[0] == "red apple"
    assert out["tags_part_2"].iloc[0] == "green pear"


# ---------------------------------------------------------------------------
# audience (audit items 6, 33, 43)
# ---------------------------------------------------------------------------

def test_audience_missing_column_matches_nobody():
    from engine.audience import AudienceManager

    df = pd.DataFrame({"email": ["asha@northwind.example", "ravi@contoso.example"], "company": ["Northwind Demo", None]})
    tagged, report = AudienceManager().evaluate_all(df)
    assert report["results"]["high_value_prospects"]["members"] == 0
    assert report["results"]["low_score_leads"]["members"] == 0
    assert report["results"]["high_value_prospects"]["errors"]
    assert not tagged["audience_high_value_prospects"].any()
    # A column that is there still works.
    assert report["results"]["incomplete_data"]["members"] == 1


def test_audience_unknown_operator_matches_nobody():
    from engine.audience import AudienceManager

    manager = AudienceManager()
    audience = manager.create_audience("demo_op", criteria=[{"field": "icp_score", "operator": "=>", "value": 10}])
    df = pd.DataFrame({"icp_score": [50, 80]})
    assert int(audience.evaluate(df).sum()) == 0
    assert "=>" in audience.last_errors[0]


def test_audience_email_criterion_ignores_engine_columns():
    from engine.audience import AudienceDefinition

    audience = AudienceDefinition("has_email")
    audience.add_criterion("email", "not_empty", True)
    df = pd.DataFrame({"email_category": ["valid", "invalid"], "work_email": [None, "ravi@contoso.example"]})
    assert audience.evaluate(df).tolist() == [False, True]


def test_audience_id_is_stable_and_not_from_builtin_hash():
    from engine.audience import AudienceDefinition

    first = AudienceDefinition("enterprise")
    second = AudienceDefinition("enterprise")
    assert first.id == second.id == "aud_" + __import__("hashlib").sha1(b"enterprise").hexdigest()[:10]


def test_audience_empty_frame_gives_zero_percent_not_nan():
    from engine.audience import AudienceManager

    df = pd.DataFrame({"icp_score": pd.Series([], dtype=float)})
    _, report = AudienceManager().evaluate_all(df)
    assert report["results"]["high_value_prospects"]["percentage"] == 0.0
    json.dumps(report, allow_nan=False)


def test_audience_blank_value_is_not_the_text_nan():
    from engine.audience import AudienceDefinition

    audience = AudienceDefinition("nan_check")
    audience.add_criterion("score", "==", "nan")
    df = pd.DataFrame({"score": [1.0, None]})
    assert int(audience.evaluate(df).sum()) == 0


# ---------------------------------------------------------------------------
# job title keywords as whole words (audit item 7)
# ---------------------------------------------------------------------------

def test_persona_director_of_marketing_is_not_technical():
    from engine.buyer_persona import classify_persona

    assert classify_persona("Director of Marketing")["persona"] == "marketing_leader"
    assert classify_persona("Sales Director")["persona"] == "sales_leader"


def test_persona_coordinator_is_not_a_decision_maker():
    from engine.buyer_persona import classify_persona

    result = classify_persona("Marketing Coordinator")
    assert result["persona"] != "business_decision_maker"
    assert result["buying_role"] != "decision_maker"


def test_persona_chief_executive_officer_is_decision_maker():
    from engine.buyer_persona import classify_persona

    result = classify_persona("Chief Executive Officer")
    assert result["persona"] == "business_decision_maker"
    assert result["buying_role"] == "decision_maker"


def test_persona_department_it_does_not_match_recruiting():
    from engine.buyer_persona import classify_persona

    with_recruiting = classify_persona("Head of Talent", department="Recruiting", seniority="director")
    assert with_recruiting["persona"] != "technical_decision_maker"
    with_security = classify_persona("Head of Guest Safety", department="Security", seniority="director")
    assert with_security["persona"] != "technical_decision_maker"
    with_it = classify_persona("Head of Engineering", department="IT")
    assert with_it["persona"] == "technical_decision_maker"


def test_persona_blank_title_cells_do_not_crash():
    from engine.buyer_persona import classify_persona, classify_personas_in_df

    assert classify_persona(None)["persona"] == "unknown"
    assert classify_persona(float("nan"))["persona"] == "unknown"
    df = pd.DataFrame({"title": ["CTO", None], "title_department": ["executive", None]})
    out, stats = classify_personas_in_df(df)
    assert out["buyer_persona"].tolist() == ["technical_decision_maker", "unknown"]
    assert stats["decision_makers"] == 1


def test_research_director_is_director_not_c_level():
    from engine.ai_research import _infer_buying_authority, _infer_seniority

    assert _infer_seniority("Director of Operations") == "director"
    assert _infer_seniority("Instructor") != "c_level"
    assert _infer_buying_authority("CTO") == "decision_maker"
    assert _infer_buying_authority("COO") == "decision_maker"
    assert _infer_buying_authority("Marketing Coordinator") == "end_user"


def test_email_writer_contractor_is_not_c_level():
    from engine.ai_email_writer import AIEmailWriter

    writer = AIEmailWriter()
    assert writer._infer_seniority("Contractor") != "c_level"
    assert writer._infer_seniority("Doctor") != "c_level"
    assert writer._infer_seniority("CTO") == "c_level"


def test_form_lead_score_instructor_is_not_senior():
    from engine.form_intelligence import FormIntelligence

    forms = FormIntelligence()
    assert "senior_title" not in forms.score_inbound_lead({"job_title": "Instructor"})["factors"]
    assert "senior_title" not in forms.score_inbound_lead({"job_title": "Marketing Coordinator"})["factors"]
    assert "senior_title" in forms.score_inbound_lead({"job_title": "VP of Sales"})["factors"]


def test_account_seniority_score_ignores_coordinator_and_doctor():
    from engine.account_scoring import AccountScorer

    df = pd.DataFrame({
        "company": ["Northwind Demo"] * 3,
        "title": ["Marketing Coordinator", "Doctor", "Instructor"],
    })
    assert AccountScorer()._compute_seniority_score(df) == 0.0
    senior = pd.DataFrame({"company": ["Northwind Demo"], "title": ["Chief Operating Officer"]})
    assert AccountScorer()._compute_seniority_score(senior) == 100.0


# ---------------------------------------------------------------------------
# dynamic_scoring (audit items 8, 43)
# ---------------------------------------------------------------------------

def test_dynamic_score_blank_number_does_not_make_row_nan():
    from engine.dynamic_scoring import DynamicScoringEngine

    df = pd.DataFrame({
        "employees": [50, None, 5000],
        "revenue": [1_000_000, 2_000_000, None],
        "industry": ["Technology", "Finance", "Retail"],
        "title": ["CEO", "Manager", "Analyst"],
        "email": ["asha@northwind.example", "ravi@contoso.example", None],
    })
    out = DynamicScoringEngine().score_with_profile(df, "icp_fit")
    assert out["icp_fit_score"].notna().all()


def test_dynamic_score_categorical_matches_whole_words_in_titles():
    from engine.dynamic_scoring import ScoringProfile

    profile = ScoringProfile("demo")
    profile.add_criterion("title", 1.0, "categorical", {"values": {"ceo": 1.0, "vp": 0.9, "director": 0.8}})
    profile.add_criterion("industry", 1.0, "categorical", {"values": {"technology": 1.0}})
    df = pd.DataFrame({
        "title": ["VP of Sales", "Chief Executive Officer", "Marketing Coordinator"],
        "industry": ["Information Technology", "Biotechnology", None],
    })
    assert profile.score(df).tolist() == [95.0, 50.0, 0.0]


def test_dynamic_score_engagement_does_not_read_another_profile_score():
    from engine.dynamic_scoring import DynamicScoringEngine

    df = pd.DataFrame({
        "employees": [10, 9000],
        "industry": ["Technology", "Retail"],
        "email": ["asha@northwind.example", "ravi@contoso.example"],
        "phone": ["+1 415 555 0101", "+1 415 555 0102"],
    })
    out = DynamicScoringEngine().score_all_profiles(df)
    # Both rows have the same engagement inputs, so the scores must match.
    assert out["engagement_score"].iloc[0] == out["engagement_score"].iloc[1]


def test_dynamic_score_single_row_uses_fixed_scale():
    from engine.dynamic_scoring import ScoringProfile

    profile = ScoringProfile("size")
    profile.add_criterion("employees", 1.0, "linear", {"min": 0, "max": 1000})
    assert profile.score(pd.DataFrame({"employees": [250]})).tolist() == [25.0]
    assert profile.score(pd.DataFrame({"employees": ["100-300"]})).tolist() == [20.0]
    # No usable number means no credit, not a neutral 50.
    assert profile.score(pd.DataFrame({"employees": ["lots"]})).tolist() == [0.0]


def test_dynamic_score_default_profile_is_not_batch_relative():
    from engine.dynamic_scoring import DynamicScoringEngine

    engine = DynamicScoringEngine()
    row = {"employees": [500], "revenue": [5_000_000], "industry": ["saas"], "title": ["Director"], "email": ["asha@northwind.example"]}
    alone = engine.score_with_profile(pd.DataFrame(row), "icp_fit")["icp_fit_score"].iloc[0]
    other = {"employees": [500, 20000], "revenue": [5_000_000, 9e9], "industry": ["saas", "retail"],
             "title": ["Director", "Intern"], "email": ["asha@northwind.example", None]}
    in_batch = engine.score_with_profile(pd.DataFrame(other), "icp_fit")["icp_fit_score"].iloc[0]
    assert alone == in_batch


def test_dynamic_score_unknown_profile_adds_no_made_up_column():
    from engine.dynamic_scoring import DynamicScoringEngine

    df = pd.DataFrame({"email": ["asha@northwind.example"]})
    out = DynamicScoringEngine().score_with_profile(df, "no_such_profile")
    assert "no_such_profile_score" not in out.columns
    assert "no_such_profile" in out.attrs["scoring_error"]


def test_audience_icp_score_fraction_is_read_as_percent():
    from engine.audience import AudienceManager

    # icp_score is stored as a fraction (0 to 1) by the scoring stage.
    df = pd.DataFrame({"icp_score": [0.82, 0.25, 0.5]})
    _, report = AudienceManager().evaluate_all(df)
    assert report["results"]["high_value_prospects"]["members"] == 1
    assert report["results"]["low_score_leads"]["members"] == 1


# ---------------------------------------------------------------------------
# account_scoring (audit items 38, 43)
# ---------------------------------------------------------------------------

def _accounts() -> pd.DataFrame:
    return pd.DataFrame({
        "company_size": ["51-200", "201-500", "51-200", "51-200"],
        "company": ["Northwind Demo", "Northwind Demo", "Northwind Demo", "Contoso Demo"],
        "title": ["VP of Sales", "Analyst", "Director of IT", "Intern"],
        "email": ["asha@northwind.example", "ravi@northwind.example", "meera@northwind.example", "dev@contoso.example"],
        "phone": ["+1 415 555 0101", None, None, None],
    })


def test_account_scoring_groups_by_company_not_company_size():
    from engine.account_scoring import AccountScorer

    out = AccountScorer().score_accounts(_accounts())
    assert out["account_contact_count"].tolist() == [3, 3, 3, 1]


def test_account_tier_distribution_counts_accounts_not_contacts():
    from engine.account_scoring import AccountScorer

    scorer = AccountScorer()
    summary = scorer.get_account_summary(scorer.score_accounts(_accounts()))
    assert summary["total_accounts"] == 2
    assert sum(summary["tier_distribution"].values()) == 2
    assert sum(summary["contact_tier_distribution"].values()) == 4


def test_account_scoring_twice_gives_same_scores():
    from engine.account_scoring import AccountScorer

    scorer = AccountScorer()
    once = scorer.score_accounts(_accounts())
    twice = scorer.score_accounts(once)
    assert once["account_score"].tolist() == twice["account_score"].tolist()


def test_account_summary_all_blank_companies_has_no_nan():
    from engine.account_scoring import AccountScorer

    df = pd.DataFrame({"company": [None, None], "email": ["asha@northwind.example", "ravi@contoso.example"]})
    scorer = AccountScorer()
    scored = scorer.score_accounts(df)
    assert scored["account_score"].isna().all()
    summary = scorer.get_account_summary(scored)
    assert summary["total_accounts"] == 0
    json.dumps(summary, allow_nan=False)


def test_account_scoring_survives_a_filtered_index():
    from engine.account_scoring import AccountScorer

    df = _accounts().iloc[[0, 2, 3]]
    out = AccountScorer().score_accounts(df)
    assert out["account_contact_count"].tolist() == [2, 2, 1]


# ---------------------------------------------------------------------------
# ai_research (audit items 11, 43)
# ---------------------------------------------------------------------------

def test_research_batch_briefs_get_distinct_ids():
    from engine.ai_research import AIResearchAgent

    agent = AIResearchAgent()
    df = pd.DataFrame({"company": ["Northwind Demo", "Contoso Demo", "Fabrikam Demo"], "employees": [10, 200, 4000]})
    out, report = agent.generate_batch_briefs(df)
    assert out["research_brief_id"].nunique() == 3
    assert agent.get_stats()["total_briefs"] == 3
    assert report["simulated"] is True


def test_research_batch_briefs_with_blank_cells_do_not_crash():
    from engine.ai_research import AIResearchAgent

    agent = AIResearchAgent()
    companies = pd.DataFrame({
        "company": ["Northwind Demo", None],
        "industry": [None, "Software"],
        "employees": [None, 250],
        "tech_stack": [None, "HubSpot, Salesforce"],
    })
    out, _ = agent.generate_batch_briefs(companies)
    brief = agent.get_brief(out["research_brief_id"].iloc[1])
    assert brief["sections"]["technology_stack"]["tech_category"] == "Marketing/Sales Tech"
    contacts = pd.DataFrame({"name": ["Asha Verma", None], "title": [None, "CTO"]})
    out, _ = agent.generate_batch_briefs(contacts, brief_type="contact")
    json.dumps(agent.list_briefs(), allow_nan=False)


def test_research_missing_size_and_revenue_read_unknown():
    from engine.ai_research import AIResearchAgent, _employee_range, _revenue_range

    assert _employee_range(float("nan")) == "Unknown"
    assert _revenue_range(float("nan")) == "Unknown"
    assert _employee_range(10) == "1-10"
    brief = AIResearchAgent().generate_company_brief({"company": "Northwind Demo"})
    assert brief["sections"]["key_metrics"]["revenue_range"] == "Unknown"
    assert brief["sections"]["key_metrics"]["employee_range"] == "Unknown"


def test_research_brief_says_it_is_simulated():
    from engine.ai_research import AIResearchAgent

    brief = AIResearchAgent().generate_company_brief({"company": "Northwind Demo"})
    assert brief["simulated"] is True and "No outside research" in brief["note"]
    assert brief["sections"]["competitive_landscape"]["available"] is False


# ---------------------------------------------------------------------------
# ai_email_writer (audit item 22, made-up claims)
# ---------------------------------------------------------------------------

def test_email_writer_blank_name_does_not_crash():
    from engine.ai_email_writer import AIEmailWriter

    writer = AIEmailWriter()
    email = writer.generate_email({"first_name": "Asha", "name": ""})
    assert email["prospect"] == "Asha"
    email = writer.generate_email({"name": None, "title": None, "industry": float("nan")})
    assert email["prospect"] == "there"
    assert "first_name" in email["placeholders_used"]


def test_email_writer_makes_no_invented_claims():
    from engine.ai_email_writer import AIEmailWriter

    writer = AIEmailWriter()
    for industry in ("Software", "Finance", "Retail"):
        email = writer.generate_email({"first_name": "Asha", "company": "Northwind Demo",
                                       "industry": industry, "employees": 250, "title": "VP Sales"})
        text_out = (email["subject"] + email["body"]).lower()
        for claim in ("3x", "40%", "growing fast", "first week", "companies like yours typically"):
            assert claim not in text_out
        assert "\n\n\n" not in email["body"]
        assert email["simulated"] is True


def test_email_writer_uses_proof_only_when_given():
    from engine.ai_email_writer import AIEmailWriter

    email = AIEmailWriter().generate_email(
        {"first_name": "Asha", "company": "Northwind Demo"},
        context={"social_proof": "Our pilot with Contoso Demo ran for two months."},
    )
    assert "Our pilot with Contoso Demo ran for two months." in email["body"]


# ---------------------------------------------------------------------------
# form_intelligence (audit item 39)
# ---------------------------------------------------------------------------

def test_form_verify_missing_name_does_not_crash():
    from engine.form_intelligence import FormIntelligence

    result = FormIntelligence().verify_submission({"email": "asha@northwind.example", "first_name": None})
    assert "missing_first_name" in result["issues"] and "missing_last_name" in result["issues"]


def test_form_domains_compare_in_lower_case():
    from engine.form_intelligence import FormIntelligence

    forms = FormIntelligence()
    result = forms.verify_submission({"email": "asha@Mailinator.com", "first_name": "Asha", "last_name": "Verma"})
    assert "disposable_email" in result["issues"]
    scored = forms.score_inbound_lead({"email": "asha@Gmail.com", "job_title": None})
    assert "personal_email" in scored["factors"]


# ---------------------------------------------------------------------------
# deliverability (audit item 9)
# ---------------------------------------------------------------------------

def test_deliverability_counts_catch_all_and_role_based_as_risky():
    from engine.deliverability import analyze_deliverability

    df = pd.DataFrame({
        "email": ["a@northwind.example", "b@northwind.example", "info@northwind.example", "c@contoso.example"],
        "email_category": ["valid", "catch-all", "role-based", "Valid"],
    })
    report = analyze_deliverability(df)
    assert report["risky_rate"] == 0.5
    assert report["valid_rate"] == 0.5
    counts = report["risk_segments"]["counts"]
    assert counts == {"safe_to_send": 2, "review_needed": 2, "do_not_send": 0, "unknown": 0}


def test_deliverability_blank_category_is_unknown_and_json_safe():
    from engine.deliverability import analyze_deliverability

    df = pd.DataFrame({"email": ["a@northwind.example", None], "email_category": ["valid", None]})
    report = analyze_deliverability(df)
    assert report["risk_segments"]["counts"]["unknown"] == 1
    json.dumps(report, allow_nan=False)


# ---------------------------------------------------------------------------
# dnc_list (audit item 10)
# ---------------------------------------------------------------------------

def test_dnc_ten_digit_number_is_not_forced_to_plus_one():
    from engine.dnc_list import DNCManager

    dnc = DNCManager()
    dnc.add_number("9876543210")
    assert dnc.check_number("+91 98765 43210")["is_dnc"] is True
    assert dnc.check_number("+1 415 555 0101")["is_dnc"] is False


def test_dnc_matches_us_number_in_every_common_spelling():
    from engine.dnc_list import DNCManager

    dnc = DNCManager()
    assert dnc.add_number("+14155550101")["added"] is True
    for spelling in ("+1 415 555 0101", "(415) 555-0101", "14155550101", "4155550101", 4155550101.0, "4155550101.0"):
        assert dnc.check_number(spelling)["is_dnc"] is True, spelling
    assert dnc.check_number("+44 4155550101")["is_dnc"] is False


def test_dnc_float_phone_column_is_matched():
    from engine.dnc_list import DNCManager

    dnc = DNCManager()
    dnc.add_number("+14155550101")
    df = pd.DataFrame({"phone": [4155550101.0, 4155550102.0, None]})
    out, report = dnc.scrub_dataframe(df)
    assert out["is_dnc"].tolist() == [True, False, False]
    assert report["dnc_found"] == 1


def test_dnc_second_phone_column_is_scrubbed():
    from engine.dnc_list import DNCManager

    dnc = DNCManager()
    dnc.add_number("+14155550101")
    df = pd.DataFrame({"phone": ["+1 415 555 0102"], "mobile": ["+1 415 555 0101"]})
    out, _ = dnc.scrub_dataframe(df)
    assert out["is_dnc"].tolist() == [True]


def test_dnc_non_number_is_not_stored_and_blank_rows_are_clean():
    from engine.dnc_list import DNCManager

    dnc = DNCManager()
    result = dnc.add_number("n/a")
    assert result["added"] is False
    assert dnc.get_stats()["total_dnc_numbers"] == 0
    df = pd.DataFrame({"phone": [None, "", "+1 415 555 0103"]}, dtype=object)
    out, _ = dnc.scrub_dataframe(df)
    assert out["is_dnc"].tolist() == [False, False, False]


def test_dnc_filter_without_phone_column_does_not_crash():
    from engine.dnc_list import DNCManager

    df = pd.DataFrame({"email": ["asha@northwind.example"]})
    out, report = DNCManager().filter_dnc(df)
    assert len(out) == 1 and report["removed"] == 0 and "error" in report


def test_dnc_bulk_import_counts_internal_numbers():
    from engine.dnc_list import DNCManager

    dnc = DNCManager()
    dnc.bulk_import(["+14155550101", "+14155550102"])
    stats = dnc.get_stats()
    assert stats["internal_numbers"] == 2 and stats["external_numbers"] == 0


def test_dnc_registries_are_marked_as_not_consulted():
    from engine.dnc_list import DNCManager

    dnc = DNCManager()
    assert dnc.get_registries()["simulated"] is True
    assert dnc.activate_registry("us_national")["simulated"] is True


# ---------------------------------------------------------------------------
# bounce_prediction (audit item 12)
# ---------------------------------------------------------------------------

def test_bounce_extra_risk_signal_never_lowers_the_score():
    from engine.bounce_prediction import predict_bounce

    df = pd.DataFrame({"email": ["joe@mailinator.com", "info@mailinator.com"]})
    out, _ = predict_bounce(df)
    plain, role = out["bounce_probability"].tolist()
    assert role >= plain >= 0.9
    assert out["bounce_risk"].tolist() == ["high", "high"]


def test_bounce_filter_without_email_column_does_not_crash():
    from engine.bounce_prediction import filter_high_bounce_risk

    df = pd.DataFrame({"company": ["Northwind Demo"]})
    out, report = filter_high_bounce_risk(df)
    assert len(out) == 1 and report["removed"] == 0 and "error" in report


def test_bounce_previous_bounce_count_is_detected():
    from engine.bounce_prediction import predict_bounce

    df = pd.DataFrame({
        "email": ["asha@northwind.example", "ravi@northwind.example", "meera@northwind.example"],
        "bounce_count": [2, 0, 1.0],
    })
    out, _ = predict_bounce(df)
    assert out["bounce_risk"].tolist() == ["high", "safe", "high"]
    # A second run must not read its own output columns as a past bounce.
    again, _ = predict_bounce(out)
    assert again["bounce_probability"].tolist() == out["bounce_probability"].tolist()


def test_bounce_country_code_domains_are_not_subdomains():
    from engine.bounce_prediction import predict_bounce

    df = pd.DataFrame({"email": ["asha@northwind.co.in", "ravi@northwind.com.br", "meera@mail.northwind.example"]})
    out, _ = predict_bounce(df)
    assert out["bounce_factors"].tolist()[:2] == ["", ""]
    assert "subdomain_email" in out["bounce_factors"].iloc[2]


def test_bounce_report_makes_no_model_claim():
    from engine import bounce_prediction
    from engine.bounce_prediction import predict_bounce

    _, report = predict_bounce(pd.DataFrame({"email": ["asha@northwind.example"]}))
    assert report["method"] == "rule_based"
    assert report["model_features_used"] == len(bounce_prediction.FEATURE_WEIGHTS) == 11
    assert "ML model" not in bounce_prediction.__doc__ and "trained" not in bounce_prediction.__doc__.lower()


def test_bounce_uses_email_column_not_email_category():
    from engine.bounce_prediction import predict_bounce

    df = pd.DataFrame({"email_category": ["valid"], "email": ["joe@mailinator.com"]})
    out, _ = predict_bounce(df)
    assert out["bounce_risk"].tolist() == ["high"]


# ---------------------------------------------------------------------------
# data_health_center (audit items 13, 14, 44)
# ---------------------------------------------------------------------------

def test_health_scan_does_not_validate_engine_email_columns():
    from engine.data_health_center import DataHealthCenter

    df = pd.DataFrame({
        "email": ["asha@northwind.example", "ravi@northwind.example", "meera@contoso.example"],
        "email_category": ["valid", "valid", "valid"],
        "consent_email": ["yes", "yes", "no"],
    })
    report = DataHealthCenter().full_scan(df)
    flagged = {issue["column"] for issue in report["issues"]}
    assert "email_category" not in flagged and "consent_email" not in flagged


def test_health_scan_number_column_is_not_a_date():
    from engine.data_health_center import DataHealthCenter

    df = pd.DataFrame({"email": ["asha@northwind.example"], "days_since_update": [12]})
    report = DataHealthCenter().full_scan(df)
    assert not [i for i in report["issues"] if i["dimension"] == "freshness"]
    assert report["dimension_scores"]["freshness"] is None


def test_health_scan_reads_timezone_aware_dates():
    from engine.data_health_center import DataHealthCenter

    df = pd.DataFrame({"email": ["asha@northwind.example"], "updated_at": ["2019-01-01T00:00:00Z"]})
    report = DataHealthCenter().full_scan(df)
    stale = [i for i in report["issues"] if i["dimension"] == "freshness"]
    assert len(stale) == 1 and stale[0]["column"] == "updated_at"


def test_health_scan_blank_phone_is_not_invalid():
    from engine.data_health_center import DataHealthCenter

    df = pd.DataFrame({"phone": ["+1 415 555 0101", None, None, None]})
    report = DataHealthCenter().full_scan(df)
    assert report["dimension_scores"]["validity"] == 100.0


def test_health_scan_has_no_placeholder_scores():
    from engine.data_health_center import DataHealthCenter

    center = DataHealthCenter()
    report = center.full_scan(pd.DataFrame({"note": ["a", "b"]}))
    assert report["dimension_scores"]["validity"] is None
    assert report["dimension_scores"]["freshness"] is None
    assert set(report["dimensions_not_measured"]) == {"validity", "freshness"}
    assert "30+" not in (center.full_scan.__doc__ or "")
    json.dumps(center.get_stats(), allow_nan=False)


def test_health_scan_checks_text_columns_on_pandas_3():
    from engine.data_health_center import DataHealthCenter

    df = pd.DataFrame({"city": ["Pune", "pune", " Austin", "Austin"]})
    report = DataHealthCenter().full_scan(df)
    dims = {issue["dimension"] for issue in report["issues"]}
    assert "consistency" in dims and "formatting" in dims


# ---------------------------------------------------------------------------
# contracts (audit item 14)
# ---------------------------------------------------------------------------

def test_contract_freshness_reads_timezone_aware_dates():
    from engine.contracts import DataContract, validate_contract

    contract = DataContract("demo").expect_freshness("updated_at", max_age_hours=24)
    result = validate_contract(pd.DataFrame({"updated_at": ["2020-01-01T00:00:00Z"]}), contract)
    assert result["passed"] is False and result["failed_checks"] == 1


def test_contract_fresh_data_passes():
    from engine.contracts import DataContract, validate_contract

    now = pd.Timestamp.now(tz="UTC").isoformat()
    contract = DataContract("demo").expect_freshness("updated_at", max_age_hours=24)
    result = validate_contract(pd.DataFrame({"updated_at": [now]}), contract)
    assert result["passed"] is True


def test_contract_any_failed_check_fails_the_contract():
    from engine.contracts import DataContract, validate_contract

    df = pd.DataFrame({"plan": ["free", "gold"], "seats": [5, 5000], "code": ["AB1", "zz"], "extra": [1, 2]})
    for contract in (
        DataContract("a").expect_values_in("plan", ["free", "pro"]),
        DataContract("b").expect_range("seats", 1, 100),
        DataContract("c").expect_pattern("code", r"[A-Z]{2}\d"),
        DataContract("d").expect_columns(["plan", "seats", "code"], strict=True),
        DataContract("e").expect_freshness("missing_col"),
    ):
        result = validate_contract(df, contract)
        assert result["failed_checks"] >= 1
        assert result["passed"] is False, contract.name


def test_contract_unique_ignores_blank_cells():
    from engine.contracts import DataContract, validate_contract

    df = pd.DataFrame({"email": ["asha@northwind.example", None, "ravi@contoso.example", None]})
    result = validate_contract(df, DataContract("demo").expect_unique("email"))
    assert result["passed"] is True
    dup = pd.DataFrame({"email": ["asha@northwind.example", "asha@northwind.example"]})
    assert validate_contract(dup, DataContract("demo").expect_unique("email"))["passed"] is False


def test_contract_range_on_text_column_does_not_pass_silently():
    from engine.contracts import DataContract, validate_contract

    df = pd.DataFrame({"seats": ["5", "many", "5000"]})
    result = validate_contract(df, DataContract("demo").expect_range("seats", 1, 100))
    assert result["passed"] is False
    assert "2 values" in result["violations"][0]["message"]


def test_contract_bad_regex_and_unknown_rule_are_reported():
    from engine.contracts import DataContract, validate_contract

    df = pd.DataFrame({"code": ["AB1"]})
    result = validate_contract(df, DataContract("demo").expect_pattern("code", "("))
    assert result["passed"] is False and "not a valid regex" in result["violations"][0]["message"]
    contract = DataContract.from_dict({"name": "demo", "quality_rules": [{"type": "no_such_rule", "column": "code"}]})
    result = validate_contract(df, contract)
    assert result["passed"] is False and result["failed_checks"] == 1


def test_contract_lists_custom_rules_as_not_evaluated():
    from engine.contracts import DataContract, validate_contract

    contract = DataContract("demo").add_custom_rule("seats_fit_plan", "check_seats")
    result = validate_contract(pd.DataFrame({"seats": [1]}), contract)
    assert result["custom_rules_not_evaluated"] == ["seats_fit_plan"]
    assert result["total_checks"] == 0


# ---------------------------------------------------------------------------
# address_standardization (audit item 15)
# ---------------------------------------------------------------------------

def test_address_state_codes_are_not_street_or_unit_words():
    from engine.address_standardization import standardize_address

    assert standardize_address("Miami FL 33101")["standardized"] == "Miami FL 33101"
    assert standardize_address("Hartford CT")["standardized"] == "Hartford CT"
    assert standardize_address("12 Main Street Hartford CT 06103")["standardized"] == "12 Main St Hartford CT 06103"


def test_address_keeps_commas_and_po_box():
    from engine.address_standardization import standardize_address

    assert standardize_address("Main Street, Springfield")["standardized"] == "Main St, Springfield"
    assert standardize_address("P.O. Box 12")["standardized"] == "PO Box 12"
    assert standardize_address("500 Park Avenue, Suite 200, New York, NY 10022")["standardized"] == \
        "500 Park Ave, Ste 200, New York, NY 10022"


def test_address_still_standardizes_plain_street_lines():
    from engine.address_standardization import standardize_address

    assert standardize_address("123 north main street apt 4")["standardized"] == "123 N main St Apt 4"
    assert standardize_address("123 oak ct")["standardized"] == "123 oak Ct"
    assert standardize_address("100 St. Charles Avenue")["standardized"] == "100 St. Charles Ave"
    assert standardize_address("West Palm Beach")["standardized"] == "West Palm Beach"
    assert standardize_address("12 Main Street South Bend IN 46601")["standardized"] == "12 Main St South Bend IN 46601"
    assert standardize_address(None) == {"standardized": "", "changes": []}


def test_address_float_zip_is_padded_for_us_rows():
    from engine.address_standardization import standardize_addresses_in_df

    df = pd.DataFrame({"state": ["Massachusetts", "CA"], "zip": [2139.0, 94105.0]})
    out, _ = standardize_addresses_in_df(df)
    assert out["zip"].tolist() == ["02139", "94105"]


def test_address_blank_rows_are_not_counted_as_changes():
    from engine.address_standardization import standardize_addresses_in_df

    df = pd.DataFrame({"state": ["CA", None, None], "zip": ["94105", None, None]})
    _, stats = standardize_addresses_in_df(df)
    assert stats["total_changes"] == 0


def test_address_non_us_postal_code_is_not_zero_padded():
    from engine.address_standardization import standardize_addresses_in_df, standardize_zip

    df = pd.DataFrame({"country": ["Australia", "United States"], "postal_code": ["2000", "2139"]})
    out, _ = standardize_addresses_in_df(df)
    assert out["postal_code"].tolist() == ["2000", "02139"]
    assert standardize_zip("2000", country="AU") == "2000"
    assert standardize_zip("2000") == "2000"
    assert standardize_zip("2139", country="US") == "02139"


def test_address_does_not_touch_email_address_columns():
    from engine.address_standardization import standardize_addresses_in_df

    df = pd.DataFrame({"email_address": ["st.dr@northwind.example"], "real_estate_type": ["ok"]})
    out, stats = standardize_addresses_in_df(df)
    assert stats["columns_processed"] == []
    assert out.equals(df)


# ---------------------------------------------------------------------------
# csv_enrichment (audit item 16, steps that never ran)
# ---------------------------------------------------------------------------

def test_csv_enrichment_keeps_leading_zeros_and_blank_integers():
    import io

    from engine.csv_enrichment import CSVEnrichmentPipeline

    csv_in = "zip,seats,note\n02139,5,a\n94105,,b\n"
    csv_out, stats = CSVEnrichmentPipeline().enrich_csv(csv_in, steps=[])
    back = pd.read_csv(io.StringIO(csv_out), dtype=str)
    assert back["zip"].tolist() == ["02139", "94105"]
    assert back["seats"].iloc[0] == "5" and pd.isna(back["seats"].iloc[1])
    assert stats["steps_executed"] == []


def test_csv_enrichment_reports_only_steps_that_ran():
    from engine.csv_enrichment import CSVEnrichmentPipeline

    pipeline = CSVEnrichmentPipeline()
    df = pd.DataFrame({"email": ["asha@northwind.example"]})
    _, stats = pipeline.enrich_dataframe(df, steps=["normalize", "enrich", "phone"])
    assert stats["steps_executed"] == ["normalize"]
    assert stats["steps_skipped"] == ["enrich", "phone"]
    _, stats = pipeline.enrich_csv("email\nasha@northwind.example\n", steps=["enrich", "validate"])
    assert stats["steps_executed"] == [] and stats["steps_skipped"] == ["enrich", "validate"]


def test_csv_enrichment_job_ids_do_not_collide():
    from engine.csv_enrichment import CSVEnrichmentPipeline

    pipeline = CSVEnrichmentPipeline()
    ids = {pipeline.enrich_csv("a\n1\n", steps=[])[1]["job_id"] for _ in range(5)}
    assert len(ids) == 5 and pipeline.get_stats()["total_jobs"] == 5


# ---------------------------------------------------------------------------
# ai_icp (audit items 17, 44)
# ---------------------------------------------------------------------------

def test_icp_description_does_not_read_us_inside_other_words():
    from engine.ai_icp import AICPDefinition

    icp = AICPDefinition()
    text_in = ("Mid-market SaaS companies, 50-500 employees, Series A-C, "
               "using HubSpot or Salesforce, VP+ decision makers")
    parsed = icp.define_from_description(text_in)["parsed_criteria"]
    assert "geography" not in parsed
    assert parsed["employees_min"] == 50 and parsed["employees_max"] == 500
    assert parsed["funding_stages"] == ["series_a", "series_b", "series_c"]
    assert icp.define_from_description("B2B business customers in the US")["parsed_criteria"]["geography"] == "US"


def test_icp_geography_matches_whole_country():
    from engine.ai_icp import AICPDefinition

    icp = AICPDefinition()
    for country, expected in (("Russia", False), ("Australia", False), ("Belarus", False),
                              ("United States", True), ("USA", True), ("us", True)):
        result = icp.score_against_icp({"country": country}, criteria={"geography": "US"})
        assert ("geography" in result["matches"]) is expected, country
    for country, expected in (("Jamaica", False), ("South Africa", False), ("Canada", True)):
        result = icp.score_against_icp({"country": country}, criteria={"geography": "CA"})
        assert ("geography" in result["matches"]) is expected, country


def test_icp_winners_accepts_numeric_outcome_and_missing_column():
    from engine.ai_icp import AICPDefinition

    icp = AICPDefinition()
    df = pd.DataFrame({"status": [1, 0, None], "employees": [200, 20, 30]})
    result = icp.analyze_winners(df)
    assert result["won_count"] == 1
    assert "error" in icp.analyze_winners(pd.DataFrame({"employees": [1]}))


def test_icp_tech_stack_text_and_blank():
    from engine.ai_icp import AICPDefinition

    icp = AICPDefinition()
    criteria = {"technologies": ["hubspot"]}
    assert "technology" in icp.score_against_icp({"tech_stack": "HubSpot, Salesforce"}, criteria=criteria)["matches"]
    assert "technology" in icp.score_against_icp({"tech_stack": None}, criteria=criteria)["mismatches"]


def test_icp_segment_reads_employee_count_and_unknown_is_not_startup():
    from engine.ai_icp import AICPDefinition

    icp = AICPDefinition()
    assert "segment" in icp.score_against_icp({"employee_count": 5000}, criteria={"segment": "enterprise"})["matches"]
    assert "segment" not in icp.score_against_icp({}, criteria={"segment": "startup"})["matches"]


def test_icp_director_plus_is_director_and_seniority_is_scored():
    from engine.ai_icp import AICPDefinition

    icp = AICPDefinition()
    parsed = icp.define_from_description("Director+ at fintech companies, $5M-$50M, Series B")["parsed_criteria"]
    assert parsed["min_seniority"] == "director"
    assert "seniority" in icp.score_against_icp({"title": "VP of Finance"}, criteria=parsed)["matches"]
    assert "seniority" in icp.score_against_icp({"title": "Analyst"}, criteria=parsed)["mismatches"]
    assert "revenue" in icp.score_against_icp({"revenue": 10_000_000}, criteria=parsed)["matches"]
    assert "funding_stage" in icp.score_against_icp({"funding_stage": "Series B"}, criteria=parsed)["matches"]


def test_icp_bool_column_does_not_crash_winner_analysis():
    from engine.ai_icp import AICPDefinition

    df = pd.DataFrame({"status": ["won", "lost", "won"], "is_partner": [True, False, True]})
    result = AICPDefinition().analyze_winners(df)
    assert result["dimensions"]["is_partner"]["type"] == "categorical"


def test_icp_score_result_is_plain_json():
    from engine.ai_icp import AICPDefinition

    icp = AICPDefinition()
    made = icp.define_from_description("Enterprise healthcare companies in Europe, funded")
    record = {"industry": float("nan"), "employees": float("nan"), "country": "Germany", "funding": float("nan")}
    result = icp.score_against_icp(record, icp_id=made["icp_id"])
    json.dumps(result, allow_nan=False)
    assert "geography" in result["matches"] and "has_funding" in result["mismatches"]
    assert made["method"] == "keyword_rules"


# ---------------------------------------------------------------------------
# duplicate_prevention (audit item 18)
# ---------------------------------------------------------------------------

def test_duplicate_check_missing_emails_are_not_equal():
    from engine.duplicate_prevention import DuplicateBlocker

    existing = pd.DataFrame({"email": [None, "ravi@contoso.example"], "name": [None, "Ravi Iyer"]}, dtype=object)
    result = DuplicateBlocker().check_record({"email": None, "name": None}, existing)
    assert result["is_duplicate"] is False and result["recommendation"] == "allow"


def test_duplicate_check_fuzzy_name_on_first_last_columns():
    from engine.duplicate_prevention import DuplicateBlocker

    existing = pd.DataFrame({
        "first_name": ["Asha", "Ravi"],
        "last_name": ["Verma", "Iyer"],
        "company_name": ["Northwind Demo", "Contoso Demo"],
    })
    blocker = DuplicateBlocker()
    hit = blocker.check_record({"first_name": "Asha", "last_name": "Verma", "company": "Northwind Demo"}, existing)
    assert hit["is_duplicate"] is True and hit["matches"][0]["match_type"] == "fuzzy_name_company"
    miss = blocker.check_record({"first_name": "Asha", "last_name": "Rao", "company": "Fabrikam Demo"}, existing)
    assert miss["is_duplicate"] is False


def test_duplicate_check_float_phone_matches():
    from engine.duplicate_prevention import DuplicateBlocker

    existing = pd.DataFrame({"phone": [4155550101.0, None]})
    result = DuplicateBlocker().check_record({"phone": "+1 415 555 0101"}, existing)
    assert result["is_duplicate"] is True and result["matches"][0]["match_type"] == "phone_match"


def test_duplicate_check_works_on_a_text_index():
    from engine.duplicate_prevention import DuplicateBlocker

    existing = pd.DataFrame({"email": ["asha@northwind.example"]}, index=["row-a"])
    result = DuplicateBlocker().check_record({"email": "ASHA@northwind.example "}, existing)
    assert result["matches"][0]["index"] == "row-a" and result["matches"][0]["position"] == 0
    json.dumps(result)


def test_duplicate_stats_count_every_check():
    from engine.duplicate_prevention import DuplicateBlocker

    existing = pd.DataFrame({"email": ["asha@northwind.example"]})
    blocker = DuplicateBlocker()
    blocker.check_record({"email": "asha@northwind.example"}, existing)
    blocker.check_record({"email": "new@contoso.example"}, existing)
    blocker.check_record({"email": "other@contoso.example"}, existing)
    stats = blocker.get_stats()
    assert stats["total_checks"] == 3 and stats["blocked"] == 1 and stats["allowed"] == 2


# ---------------------------------------------------------------------------
# before_after (audit items 19, 49)
# ---------------------------------------------------------------------------

def test_preview_dropped_row_is_not_a_wall_of_changes():
    from engine.before_after import BeforeAfterPreview

    before = pd.DataFrame({"name": ["Asha Verma", "Ravi Iyer", "Meera Rao"], "seats": [1, 2, 3]})
    after = before.drop(index=0)
    preview = BeforeAfterPreview().create_preview("p1", before, after, "dedupe")
    assert preview["summary"]["cells_changed"] == 0
    assert preview["summary"]["records_removed"] == 1


def test_preview_int_to_float_is_not_a_change():
    from engine.before_after import BeforeAfterPreview

    before = pd.DataFrame({"seats": [1, 2, 3], "city": ["Pune", None, "Austin"]})
    after = pd.DataFrame({"seats": [1.0, 2.0, 4.0], "city": ["Pune", None, "Austin"]})
    preview = BeforeAfterPreview().create_preview("p2", before, after, "retype")
    assert preview["summary"]["cells_changed"] == 1
    assert preview["sample_changes"][0]["row"] == 2


def test_preview_blank_cell_is_shown_as_missing_not_text():
    from engine.before_after import BeforeAfterPreview

    before = pd.DataFrame({"city": ["Pune", None]})
    after = pd.DataFrame({"city": ["Pune", "Austin"]})
    preview = BeforeAfterPreview().create_preview("p3", before, after, "fill")
    assert preview["sample_changes"] == [{"row": 1, "column": "city", "before": None, "after": "Austin"}]


# ---------------------------------------------------------------------------
# alerts (audit items 20, 47)
# ---------------------------------------------------------------------------

def test_duplicate_alert_ignores_blank_emails():
    from engine.alerts import check_duplicate_alert

    emails = [f"person{i}@northwind.example" for i in range(5)] + [None] * 5
    assert check_duplicate_alert(pd.DataFrame({"email_normalized": emails})) is None
    dup = pd.DataFrame({"email_normalized": ["a@northwind.example"] * 4 + [None]})
    alert = check_duplicate_alert(dup)
    assert alert is not None and alert["value"] == 0.75


def test_stale_alert_counts_text_and_nullable_flags():
    from engine.alerts import check_stale_alert

    for flags in (pd.Series([True, True, None, False], dtype=object),
                  pd.Series([True, True, None, False], dtype="boolean"),
                  pd.Series(["True", "true", "", "False"])):
        alert = check_stale_alert(pd.DataFrame({"is_stale": flags}))
        assert alert is not None and alert["value"] == 0.5
        json.dumps(alert)


def test_run_all_alerts_checks_schema_only_when_asked():
    from engine.alerts import run_all_alerts

    df = pd.DataFrame({"email": ["asha@northwind.example"]})
    assert [a["type"] for a in run_all_alerts(df)] == []
    alerts = run_all_alerts(df, expected_columns=["email", "phone"])
    assert [a["type"] for a in alerts] == ["schema_drift"]
    json.dumps(alerts)


# ---------------------------------------------------------------------------
# formatting_rules (audit items 21, 44, 49)
# ---------------------------------------------------------------------------

def test_formatting_replace_without_arrow_changes_nothing():
    from engine.formatting_rules import FormattingRule

    rule = FormattingRule("r1", "bad", "city", "not_empty", "", "replace", "Pune")
    assert rule.apply("Austin") == "Austin"


def test_formatting_replace_keeps_spaces_and_never_inserts_everywhere():
    from engine.formatting_rules import FormattingRule

    assert FormattingRule("r2", "space", "code", "not_empty", "", "replace", " ->_").apply("a b") == "a_b"
    assert FormattingRule("r3", "empty", "code", "not_empty", "", "replace", "->_").apply("ab") == "ab"


def test_formatting_unknown_rule_set_applies_nothing():
    from engine.formatting_rules import FormattingRulesEngine

    engine = FormattingRulesEngine()
    engine.add_rule("upper", "Upper city", "city", "not_empty", "", "uppercase")
    df = pd.DataFrame({"city": ["pune"]})
    out, report = engine.apply_rules(df, rule_set="no_such_set")
    assert out["city"].tolist() == ["pune"] and report["total_changes"] == 0 and "error" in report
    out, report = engine.apply_rules(df, rule_ids=[])
    assert out["city"].tolist() == ["pune"] and report["rules_evaluated"] == 0
    out, report = engine.apply_rules(df)
    assert out["city"].tolist() == ["PUNE"]


def test_formatting_rule_on_number_column_does_not_crash():
    from engine.formatting_rules import FormattingRulesEngine

    engine = FormattingRulesEngine()
    engine.add_rule("tag", "Tag seats", "seats", "not_empty", "", "suffix", " seats")
    out, report = engine.apply_rules(pd.DataFrame({"seats": [5, 12]}))
    assert out["seats"].tolist() == ["5 seats", "12 seats"] and report["total_changes"] == 2


def test_formatting_bad_rule_is_skipped_and_reported():
    from engine.formatting_rules import FormattingRulesEngine

    engine = FormattingRulesEngine()
    assert "error" in engine.add_rule("bad_regex", "Bad", "city", "matches_regex", "(", "uppercase")
    assert "error" in engine.add_rule("bad_action", "Bad", "city", "not_empty", "", "explode")
    out, report = engine.apply_rules(pd.DataFrame({"city": ["pune"]}, index=[7]))
    assert out["city"].tolist() == ["pune"]
    assert [s["rule_id"] for s in report["skipped"]] == ["bad_regex", "bad_action"]


# ---------------------------------------------------------------------------
# ai_columns (audit item 23)
# ---------------------------------------------------------------------------

def test_recency_column_does_not_pick_last_name_as_the_date():
    from engine.ai_columns import add_recency_column

    df = pd.DataFrame({
        "first_name": ["Asha", "Ravi"],
        "last_name": ["Verma", "Iyer"],
        "updated_at": ["2020-01-01", "2021-06-15"],
    })
    out = add_recency_column(df)
    assert out["days_since_update"].notna().all()
    assert (out["days_since_update"] > 365).all()


def test_recency_column_reads_timezone_aware_dates():
    from engine.ai_columns import add_recency_column

    df = pd.DataFrame({"updated_at": pd.to_datetime(["2020-01-01T00:00:00Z", None], utc=True)})
    out = add_recency_column(df)
    assert out["days_since_update"].iloc[0] > 365 and pd.isna(out["days_since_update"].iloc[1])
    text_dates = pd.DataFrame({"updated_at": ["2020-01-01T00:00:00+05:30", "not a date"]})
    out = add_recency_column(text_dates, date_field="updated_at")
    assert out["days_since_update"].iloc[0] > 365 and pd.isna(out["days_since_update"].iloc[1])


def test_formula_column_uses_the_constant():
    from engine.ai_columns import add_formula_column

    df = pd.DataFrame({"revenue": [5000, 12000]})
    assert add_formula_column(df, "revenue_k", "{revenue} / 1000")["revenue_k"].tolist() == [5.0, 12.0]
    assert add_formula_column(df, "plus", "({revenue} + 1000) * 2")["plus"].tolist() == [12000.0, 26000.0]


def test_formula_column_blank_stays_blank_not_zero():
    from engine.ai_columns import add_formula_column

    df = pd.DataFrame({"revenue": [100, None, 50], "employees": [10, 5, 0]})
    per_head = add_formula_column(df, "per_head", "{revenue} / {employees}")["per_head"]
    assert per_head.iloc[0] == 10.0 and pd.isna(per_head.iloc[1]) and pd.isna(per_head.iloc[2])
    total = add_formula_column(df, "total", "{revenue} + {employees}")["total"]
    assert pd.isna(total.iloc[1])


def test_formula_column_reports_what_it_cannot_read():
    from engine.ai_columns import add_formula_column

    df = pd.DataFrame({"revenue": [100]})
    out = add_formula_column(df, "bad", "{revenue} ** 2")
    assert out["bad"].isna().all() and "column_error" in out.attrs
    out = add_formula_column(df, "bad", "{missing} / 2")
    assert out["bad"].isna().all() and "missing" in out.attrs["column_error"]
    assert "column_error" not in add_formula_column(out, "ok", "{revenue} * 2").attrs


def test_completeness_column_twice_gives_same_numbers():
    from engine.ai_columns import add_completeness_column

    df = pd.DataFrame({"name": ["Asha Verma", None], "city": ["Pune", None]})
    once = add_completeness_column(df)
    twice = add_completeness_column(once)
    assert once["row_completeness"].tolist() == [100.0, 0.0]
    assert twice["row_completeness"].tolist() == [100.0, 0.0]


def test_conditional_column_bad_values_do_not_crash():
    from engine.ai_columns import add_conditional_column

    df = pd.DataFrame({"note": ["call (later)", None], "seats": [5, 50]})
    rules = [
        {"condition": {"field": "note", "operator": "contains", "value": "("}, "result": "bracket"},
        {"condition": {"field": "note", "operator": "matches", "value": "("}, "result": "regex"},
        {"condition": {"field": "seats", "operator": "greater_than", "value": "abc"}, "result": "big"},
        {"condition": {"field": "no_such_column", "operator": "equals", "value": "x"}, "result": "ghost"},
    ]
    out = add_conditional_column(df, "tag", rules, default=0)
    assert out["tag"].tolist() == ["bracket", 0]
    assert "rule 2" in out.attrs["column_error"] and "rule 3" in out.attrs["column_error"]
    assert "no_such_column" in out.attrs["column_error"]


def test_conditional_column_blank_is_not_the_text_nan():
    from engine.ai_columns import add_conditional_column

    df = pd.DataFrame({"note": ["nan", None]}, dtype=object)
    rules = [{"condition": {"field": "note", "operator": "equals", "value": "nan"}, "result": "hit"}]
    assert add_conditional_column(df, "tag", rules)["tag"].tolist()[0] == "hit"
    assert pd.isna(add_conditional_column(df, "tag", rules)["tag"].tolist()[1])


def test_pattern_and_bucket_columns_report_bad_input():
    from engine.ai_columns import add_bucket_column, add_pattern_column

    df = pd.DataFrame({"industry": ["Software", "Banking"], "seats": [5, 500]})
    out = add_pattern_column(df, "group", "industry", {"Broken": "(", "Finance": "bank"})
    assert out["group"].tolist() == ["Other", "Finance"] and "Broken" in out.attrs["column_error"]
    out = add_bucket_column(df, "size", "seats", [{"min": None, "max": 50, "label": "Small"},
                                                  {"min": "x", "label": "Bad"}])
    assert out["size"].tolist() == ["Small", "Unknown"] and "bucket 2" in out.attrs["column_error"]


# ---------------------------------------------------------------------------
# buying_stage (audit item 24)
# ---------------------------------------------------------------------------

def test_buying_stage_inactive_is_not_a_customer():
    from engine.buying_stage import BuyingStageClassifier

    df = pd.DataFrame({"status": ["Inactive", "Closed Won", "active", None]})
    out = BuyingStageClassifier().classify(df)
    assert out["buying_stage"].tolist() == ["unaware", "customer", "customer", "unaware"]


def test_buying_stage_ignores_unrelated_score_columns():
    from engine.buying_stage import BuyingStageClassifier

    df = pd.DataFrame({"quality_score": [90], "deliverability_score": [99]})
    assert BuyingStageClassifier().classify(df)["buying_stage"].tolist() == ["unaware"]
    scored = pd.DataFrame({"lead_score": [80, 10], "icp_score": [0.1, 0.9]})
    assert BuyingStageClassifier().classify(scored)["buying_stage"].tolist() == ["decision", "decision"]


def test_buying_stage_zero_visits_is_not_engagement():
    from engine.buying_stage import BuyingStageClassifier

    df = pd.DataFrame({"website_visits": [0, 3, None]})
    assert BuyingStageClassifier().classify(df)["buying_stage"].tolist() == ["unaware", "awareness", "unaware"]


def test_buying_stage_second_run_does_not_read_its_own_columns():
    from engine.buying_stage import BuyingStageClassifier

    classifier = BuyingStageClassifier()
    df = pd.DataFrame({"email_status": ["active", "valid"], "stage": ["demo booked", "new"]})
    once = classifier.classify(df)
    twice = classifier.classify(once)
    assert once["buying_stage"].tolist() == ["decision", "unaware"]
    assert twice["buying_stage"].tolist() == once["buying_stage"].tolist()
    json.dumps(classifier.get_stage_distribution(twice), allow_nan=False)


# ---------------------------------------------------------------------------
# catch_all_detection (audit items 25, 49)
# ---------------------------------------------------------------------------

def test_catch_all_normal_small_domain_is_not_flagged():
    from engine.catch_all_detection import _analyze_domain_pattern, detect_catch_all

    result = _analyze_domain_pattern(["asha.verma", "ravi.iyer", "meera.rao", "dev.shah"], "northwind.example")
    assert result["prediction"] == "not_catch_all"
    emails = [f"{name}@northwind.example" for name in ("asha.verma", "ravi.iyer", "meera.rao", "dev.shah")]
    out, report = detect_catch_all(pd.DataFrame({"email": emails}))
    assert set(out["catch_all_prediction"]) == {"not_catch_all"}
    assert report["method"] == "pattern_heuristic"


def test_catch_all_random_addresses_are_still_flagged():
    from engine.catch_all_detection import detect_catch_all

    emails = [f"{code}@contoso.example" for code in ("x9k2m4p7q1z8", "b7n3v5c1x9k2", "q2w4e6r8t0y1", "m1n2b3v4c5x6")]
    df = pd.DataFrame({"email_category": ["valid"] * 5, "email": emails + [None]})
    out, report = detect_catch_all(df)
    assert out["catch_all_prediction"].tolist() == ["likely_catch_all"] * 4 + ["unknown"]
    assert report["likely_catch_all_domains"] == ["contoso.example"]
    assert "_domain" not in out.columns


# ---------------------------------------------------------------------------
# field_history (audit items 26, 49)
# ---------------------------------------------------------------------------

def test_field_history_record_id_is_not_middle_name():
    from engine.field_history import FieldHistoryTracker

    before = pd.DataFrame({"first_name": ["Asha"], "middle_name": ["K"], "last_name": ["Verma"],
                           "is_valid": [True], "email": ["asha@northwind.example"], "city": ["pune"]})
    tracker = FieldHistoryTracker()
    tracker.track_changes(before, before.assign(city=["Pune"]))
    assert tracker.get_recent_changes()[0]["record_id"] == "asha@northwind.example"


def test_field_history_records_new_columns_and_added_and_removed_rows():
    from engine.field_history import FieldHistoryTracker

    before = pd.DataFrame({"email": ["asha@northwind.example", "ravi@northwind.example"]}, index=[0, 1])
    after = pd.DataFrame({"email": ["asha@northwind.example", "meera@northwind.example"],
                          "country": ["IN", None]}, index=[0, 2])
    tracker = FieldHistoryTracker()
    report = tracker.track_changes(before, after)
    assert report["columns_added"] == ["country"]
    assert report["records_added"] == 1 and report["records_removed"] == 1
    seen = [(c["record_id"], c["field"], c["old_value"], c["new_value"]) for c in tracker.get_recent_changes()]
    assert ("asha@northwind.example", "country", None, "IN") in seen
    assert ("ravi@northwind.example", "_record", "present", None) in seen
    assert ("meera@northwind.example", "_record", None, "present") in seen
    assert report["changes_recorded"] == 3


def test_field_history_counts_changed_rows_and_ignores_type_only_changes():
    from engine.field_history import FieldHistoryTracker

    before = pd.DataFrame({
        "email": ["asha@northwind.example", "ravi@northwind.example", "meera@northwind.example"],
        "seats": [5, 10, 20],
        "city": pd.Series([float("nan"), "Delhi", None], dtype=object),
    })
    after = before.assign(seats=[5.0, 10.0, 20.0], city=["Pune", "Delhi", None])
    tracker = FieldHistoryTracker()
    report = tracker.track_changes(before, after)
    assert report["changes_recorded"] == 1 and report["records_affected"] == 1
    assert report["fields_changed"] == {"city": 1}
    assert tracker.get_recent_changes()[0]["old_value"] is None
    assert tracker.revert_field("asha@northwind.example", "city")["previous_value"] is None


# ---------------------------------------------------------------------------
# field_mapping (audit item 27)
# ---------------------------------------------------------------------------

def test_field_mapping_never_creates_two_columns_with_one_name():
    from engine.field_mapping import FieldMapper

    df = pd.DataFrame({"work_email": ["asha@northwind.example"], "email": ["old@northwind.example"]})
    out, report = FieldMapper().apply_mapping(df, field_map={"work_email": "email"})
    assert list(out.columns) == ["work_email", "email"]
    assert report["conflicts"][0]["source"] == "work_email" and report["fields_mapped"] == 0
    # Swapping two names is fine: both columns move.
    out, report = FieldMapper().apply_mapping(df, field_map={"work_email": "email", "email": "work_email"})
    assert list(out.columns) == ["email", "work_email"] and report["conflicts"] == []
    assert out["email"].tolist() == ["asha@northwind.example"]


def test_field_mapping_transforms_keep_blanks_blank():
    from engine.field_mapping import FieldMapper, _apply_transform

    mapper = FieldMapper()
    mapper.create_mapping("m1", "Demo", "csv", "crm", {"Name": "name"},
                          transforms={"Name": "lowercase", "seats": "to_int", "opted_in": "boolean",
                                      "city": "strip", "notes": "shout"})
    df = pd.DataFrame({"Name": ["Asha Verma", None], "seats": ["12", "many"], "opted_in": ["Yes", None],
                       "city": [" Pune ", None], "notes": ["a", "b"]})
    out, report = mapper.apply_mapping(df, mapping_id="m1")
    assert out["name"].tolist()[0] == "asha verma" and pd.isna(out["name"].tolist()[1])
    assert out["seats"].tolist()[0] == 12 and pd.isna(out["seats"].tolist()[1])
    assert out["opted_in"].tolist() == [True, None]
    assert out["city"].tolist()[0] == "Pune" and pd.isna(out["city"].tolist()[1])
    assert "shout" in report["transform_errors"][0] and out["notes"].tolist() == ["a", "b"]
    assert _apply_transform(pd.Series(["7", "8.9", "-2.5"]), "to_int").tolist() == [7, 8, -2]


def test_field_mapping_unknown_mapping_id_is_an_error():
    from engine.field_mapping import FieldMapper

    df = pd.DataFrame({"email": ["asha@northwind.example"]})
    out, report = FieldMapper().apply_mapping(df, mapping_id="no_such_mapping")
    assert "no_such_mapping" in report["error"] and list(out.columns) == ["email"]


# ---------------------------------------------------------------------------
# company_hierarchy (audit item 29)
# ---------------------------------------------------------------------------

def test_company_hierarchy_moving_a_child_leaves_no_copy_and_no_loop():
    from engine.company_hierarchy import CompanyHierarchy

    tree = CompanyHierarchy()
    for company_id, staff in (("A", 100), ("B", 10), ("C", 1)):
        tree.add_company(company_id, f"{company_id} Demo", employees=staff)
    tree.set_parent("B", "A")
    tree.set_parent("B", "A")
    assert [c["company"]["id"] for c in tree.get_children("A")] == ["B"]
    assert tree.aggregate_employees("A")["total_employees"] == 110
    tree.set_parent("B", "C")
    assert tree.get_children("A") == []
    assert tree.set_parent("A", "B")["status"] == "linked"
    assert tree.get_full_tree("A")["children"] == []
    full = tree.get_full_tree("C")
    assert full["total_descendants"] == 2
    assert full["children"][0]["children"][0]["company"]["id"] == "A"
    assert "error" in tree.set_parent("C", "A")
    assert tree.aggregate_employees("C")["total_employees"] == 111


# ---------------------------------------------------------------------------
# dsar (audit items 30, 45)
# ---------------------------------------------------------------------------

def test_dsar_unknown_type_is_rejected_not_turned_into_access():
    from engine.dsar import DSARManager

    manager = DSARManager()
    bad = manager.create_request("asha@northwind.example", "audit me")
    assert bad.status == "rejected" and bad.request_type != "access"
    assert "Unknown request type" in bad.to_dict()["error"]
    assert manager.create_request("asha@northwind.example", "erasure").request_type == "deletion"
    assert manager.create_request("asha@northwind.example", "Access").request_type == "access"
    assert "error" in manager.process_access_request(bad.id, pd.DataFrame({"email": ["asha@northwind.example"]}))


def test_dsar_missing_email_does_not_crash():
    from engine.dsar import DSARManager

    manager = DSARManager()
    request = manager.create_request(None, "deletion")
    assert request.status == "rejected" and request.subject_email == ""
    df = pd.DataFrame({"email": ["", None, "asha@northwind.example"]})
    out, result = manager.process_deletion_request(request.id, df)
    assert len(out) == 3 and "error" in result


def test_dsar_access_request_cannot_delete_rows():
    from engine.dsar import DSARManager

    manager = DSARManager()
    df = pd.DataFrame({"email": ["asha@northwind.example", "ravi@northwind.example"]})
    access = manager.create_request("asha@northwind.example", "access")
    out, result = manager.process_deletion_request(access.id, df)
    assert len(out) == 2 and "error" in result and access.status == "pending"
    deletion = manager.create_request(" Asha@Northwind.example ", "deletion")
    out, result = manager.process_deletion_request(deletion.id, df)
    assert out["email"].tolist() == ["ravi@northwind.example"] and result["records_deleted"] == 1


def test_dsar_deletion_states_its_scope_and_audit_log_has_no_plain_email():
    from engine.dsar import DSARManager

    manager = DSARManager()
    df = pd.DataFrame({"work_email": ["asha@northwind.example", None],
                       "alt_emails": [None, "info@northwind.example; asha@northwind.example"]})
    request = manager.create_request("asha@northwind.example", "deletion")
    out, result = manager.process_deletion_request(request.id, df)
    assert len(out) == 0 and result["records_deleted"] == 2
    assert result["scope"] == "data_frame_only" and "nothing else" in result["note"]
    assert "asha@northwind.example" not in json.dumps(manager.audit_log)
    manager.redact_subject(request.id)
    assert "asha@northwind.example" not in json.dumps(manager.list_requests())
    json.dumps(manager.get_stats(), allow_nan=False)


def test_dsar_access_counts_every_row_and_needs_an_email_column():
    from engine.dsar import DSARManager

    manager = DSARManager()
    request = manager.create_request("asha@northwind.example", "access")
    result = manager.process_access_request(request.id, pd.DataFrame({"name": ["Asha Verma"]}))
    assert "error" in result and request.status == "pending"
    df = pd.DataFrame({"email": ["asha@northwind.example", None, "asha@northwind.example"],
                       "name": ["Asha Verma", "Ravi Iyer", "Asha Verma"]})
    assert manager.process_access_request(request.id, df)["records_found"] == 2


# ---------------------------------------------------------------------------
# dashboard (audit item 31)
# ---------------------------------------------------------------------------

def test_dashboard_escapes_values_and_names(tmp_path):
    from engine.dashboard import generate_dashboard

    attack = "<img src=x onerror=alert(1)>"
    df = pd.DataFrame({"first_name": [attack], "company": [attack], "email_category": [attack],
                       "tier": [attack], "composite": [0.5]})
    profile = {"total_records": 1, "columns": {attack: {"fill_rate": 0.5}}}
    path = generate_dashboard(df, profile, {"records_merged": attack}, {"total_changes": attack},
                              {"stale_records": attack}, output_path=tmp_path / "dashboard.html")
    page = path.read_text(encoding="utf-8")
    assert attack not in page
    assert page.count("&lt;img src=x onerror=alert(1)&gt;") >= 8


def test_dashboard_empty_frame_does_not_crash(tmp_path):
    from engine.dashboard import generate_dashboard

    df = pd.DataFrame({"composite": pd.Series([], dtype=float), "completeness": pd.Series([], dtype=float)})
    path = generate_dashboard(df, {"total_records": 0, "columns": {"email": {"fill_rate": None}}}, {}, {},
                              output_path=tmp_path / "empty.html")
    page = path.read_text(encoding="utf-8")
    assert "n/a" in page and "nan%" not in page


# ---------------------------------------------------------------------------
# export_formats (audit item 32)
# ---------------------------------------------------------------------------

def test_sql_export_quotes_table_and_column_names():
    from engine.export_formats import export_sql_inserts

    df = pd.DataFrame({'na"me': ["Asha's Demo"], "seats": [5]})
    sql = export_sql_inserts(df, "leads; DROP TABLE x; --")
    assert sql == "INSERT INTO \"leads; DROP TABLE x; --\" (\"na\"\"me\", \"seats\") VALUES ('Asha''s Demo', 5);"
    assert export_sql_inserts(pd.DataFrame({"a": [None]}), "crm.leads") == 'INSERT INTO "crm"."leads" ("a") VALUES (NULL);'


def test_crm_export_reads_the_exact_column_not_a_longer_name():
    from engine.export_formats import export_hubspot_ready, export_salesforce_ready

    df = pd.DataFrame({"company_size": ["51-200"], "company": ["Northwind Demo"], "email_category": ["valid"],
                       "email": ["asha@northwind.example"], "employees": [250.0], "phone": [None]})
    properties = {p["property"]: p["value"] for p in export_hubspot_ready(df)[0]["properties"]}
    assert properties == {"email": "asha@northwind.example", "company": "Northwind Demo",
                          "numberofemployees": "250"}
    record = export_salesforce_ready(df)[0]
    assert record["Company"] == "Northwind Demo" and record["Email"] == "asha@northwind.example"
    assert "Phone" not in record
    only_size = pd.DataFrame({"company_size": ["51-200"], "work_email": ["asha@northwind.example"]})
    assert export_salesforce_ready(only_size) == [{"attributes": {"type": "Lead"}, "Email": "asha@northwind.example"}]


def test_webhook_export_batch_size_zero_and_jsonl_values():
    from engine.export_formats import export_jsonl, export_webhook_payload

    df = pd.DataFrame({"name": ["Asha Verma", "Ravi Iyer"], "seats": [5, None]})
    assert len(export_webhook_payload(df, {"batch_size": 0})) == 2
    assert len(export_webhook_payload(df, {"batch_size": "x"})) == 2
    assert len(export_webhook_payload(df, {"batch_size": 2})) == 1
    lines = [json.loads(line) for line in export_jsonl(df).split("\n")]
    assert lines == [{"name": "Asha Verma", "seats": 5.0}, {"name": "Ravi Iyer", "seats": None}]


# ---------------------------------------------------------------------------
# duplicate_alerts (audit item 33)
# ---------------------------------------------------------------------------

_SURNAMES = ["Verma", "Iyer", "Rao", "Shah", "Mehta", "Nair", "Kapoor", "Bose", "Dutta", "Gill", "Joshi", "Khan"]


def test_duplicate_alert_ids_are_unique_and_acknowledge_hits_the_right_one():
    from engine.duplicate_alerts import DuplicateAlertEngine

    engine = DuplicateAlertEngine()
    df = pd.DataFrame({"email": ["asha@northwind.example"] * 4 + ["ravi@northwind.example"]})
    first = engine.scan_for_duplicates(df)["alerts"]
    second = engine.scan_for_duplicates(df)["alerts"]
    ids = [alert["id"] for alert in first + second]
    assert len(ids) >= 2 and len(set(ids)) == len(ids)
    assert engine.acknowledge_alert(second[0]["id"]) is True
    by_id = {alert["id"]: alert for alert in engine.get_alerts()}
    assert by_id[second[0]["id"]]["acknowledged"] is True
    assert by_id[first[0]["id"]]["acknowledged"] is False


def test_duplicate_alert_blank_emails_are_not_duplicates():
    from engine.duplicate_alerts import DuplicateAlertEngine

    df = pd.DataFrame({"email": ["", "", "", None, None, "asha@northwind.example"]})
    result = DuplicateAlertEngine().scan_for_duplicates(df)
    assert result["exact_duplicates"] == 0 and result["alerts"] == []
    json.dumps(result, allow_nan=False)


def test_duplicate_alert_same_first_name_is_not_a_fuzzy_hit():
    from engine.duplicate_alerts import DuplicateAlertEngine

    df = pd.DataFrame({
        "first_name": ["Asha"] * 12,
        "last_name": _SURNAMES,
        "email": [f"asha.{name.lower()}@northwind.example" for name in _SURNAMES],
    })
    assert DuplicateAlertEngine().scan_for_duplicates(df)["fuzzy_candidates"] == 0
    twin = df.assign(last_name=["Verma", "Verma"] + _SURNAMES[2:])
    assert DuplicateAlertEngine().scan_for_duplicates(twin)["fuzzy_candidates"] == 1
    only_first = df.drop(columns=["last_name"])
    assert DuplicateAlertEngine().scan_for_duplicates(only_first)["fuzzy_candidates"] == 0


# ---------------------------------------------------------------------------
# association (audit items 34, 49)
# ---------------------------------------------------------------------------

def test_association_blank_company_matches_nothing():
    from engine.association import AssociationManager

    contacts = pd.DataFrame({"email": [None, "ravi@contoso.example"], "company": [None, "Contoso Demo"]})
    companies = pd.DataFrame({"company": [None, "Contoso Demo"], "domain": [None, "contoso.example"]})
    out, report = AssociationManager().associate_contacts_to_companies(contacts, companies)
    assert pd.isna(out["associated_company_id"].iloc[0])
    assert out["associated_company_id"].iloc[1] == 1 and report["matched"] == 1


def test_association_counts_this_run_and_works_on_a_text_index():
    from engine.association import AssociationManager

    contacts = pd.DataFrame({"email": ["asha@northwind.example", "meera@other.example"],
                             "company_size": ["51-200", "1-10"],
                             "company": ["Northwind Demo", "Northwind Demo Ltd"]}, index=["c-1", "c-2"])
    companies = pd.DataFrame({"name": ["Northwind Demo"],
                              "domain": ["https://www.northwind.example/about"]}, index=["acct-9"])
    manager = AssociationManager()
    out, report = manager.associate_contacts_to_companies(contacts, companies)
    assert out["associated_company_id"].tolist() == ["acct-9", "acct-9"]
    assert out["association_method"].tolist() == ["domain_match", "name_fuzzy"]
    assert report["by_method"] == {"domain_match": 1, "name_fuzzy": 1}
    out, report = manager.associate_contacts_to_companies(contacts, companies)
    assert report["by_method"] == {"domain_match": 1, "name_fuzzy": 1}
    assert manager.get_stats()["total_associations"] == 4
    json.dumps(manager.get_associations(), allow_nan=False)


def test_auto_associate_keeps_user_columns_and_blank_emails():
    from engine.association import AssociationManager

    df = pd.DataFrame({"email": ["asha@northwind.example", "Ravi@Northwind.example", None],
                       "_domain": ["keep", "keep", "keep"]})
    out, report = AssociationManager().auto_associate_by_domain(df)
    assert out["_domain"].tolist() == ["keep", "keep", "keep"]
    assert report["largest_groups"] == {"northwind.example": 2} and report["contacts_grouped"] == 2
    json.dumps(report, allow_nan=False)


# ---------------------------------------------------------------------------
# documentation (audit items 35, 43)
# ---------------------------------------------------------------------------

def test_documentation_semantic_types_use_whole_words():
    from engine.documentation import _infer_semantic_type

    words = pd.Series(["x"])
    numbers = pd.Series([1.5])
    expected = {
        "linkedin_url": "social_profile", "is_valid": "boolean_flag", "confidence": "text",
        "account_name": "organization", "designation": "job_title", "middle_name": "person_name",
        "company_size": "text", "email_category": "category", "hotel": "text", "work_email": "email_address",
        "jobTitle": "job_title", "website": "url", "created_at": "timestamp",
    }
    for name, kind in expected.items():
        assert _infer_semantic_type(name, words) == kind, name
    assert _infer_semantic_type("lifetime_value", numbers) == "numeric"
    assert _infer_semantic_type("employee_count", numbers) == "count"


def test_documentation_empty_frame_has_no_nan():
    from engine.documentation import generate_data_dictionary, generate_dataset_documentation

    df = pd.DataFrame({"email": pd.Series([], dtype=object), "seats": pd.Series([], dtype=float)})
    json.dumps(generate_dataset_documentation(df), allow_nan=False)
    assert "nan" not in generate_data_dictionary(df)


def test_documentation_text_stats_and_relationships_say_how_they_were_found():
    from engine.documentation import generate_dataset_documentation

    df = pd.DataFrame({"email": ["asha@northwind.example", "ravi@contoso.example"],
                       "domain": ["northwind.example", "other.example"],
                       "city": ["Pune", "Delhi"], "lead_score": [10, 90], "tier": ["A", "B"]})
    doc = generate_dataset_documentation(df)
    city = next(c for c in doc["columns"] if c["name"] == "city")
    assert city["stats"]["max_length"] == 5 and city["stats"]["top_value"] in ("Pune", "Delhi")
    links = {(r["source"], r.get("target")): r for r in doc["relationships"]}
    assert links[("email", "domain")]["basis"] == "column_names"
    assert links[("email", "domain")]["match_rate"] == 0.5
    assert links[("lead_score", "tier")]["basis"] == "column_names"
    assert not any(chr(0x2014) in note for note in doc["usage_notes"])
    df["domain"] = ["northwind.example", "contoso.example"]
    confirmed = generate_dataset_documentation(df)["relationships"][0]
    assert confirmed["basis"] == "data_check" and confirmed["type"] == "derived_from"


# ---------------------------------------------------------------------------
# bulk_verification (audit item 36)
# ---------------------------------------------------------------------------

def test_bulk_verify_rejects_double_dots_and_edge_dots():
    from engine.bulk_verification import BulkVerifier

    verifier = BulkVerifier()
    bad_values = ("asha@northwind..example", ".asha@northwind.example", "asha.@northwind.example",
                  "as..ha@northwind.example", "asha@-northwind.example", "asha@northwind", None, 12345)
    for bad in bad_values:
        assert verifier._verify_email(bad)["status"] == "invalid", bad
    assert verifier._verify_email(" Asha.Verma@Northwind.example ")["status"] == "valid"


def test_bulk_verify_summary_counts_risky_apart_and_reason_is_plain():
    from engine.bulk_verification import BulkVerifier

    result = BulkVerifier().verify_batch(
        emails=["asha@northwind.example", "info@northwind.example", "not an email"],
        phones=[4155550101.0, "12"],
    )
    assert result["email_summary"] == {"total": 3, "valid": 1, "risky": 1, "invalid": 1, "valid_pct": 33.3}
    assert result["emails"][0]["reason"] == "syntax_ok" and result["emails"][0]["mailbox_checked"] is False
    assert result["phones"][0]["digits"] == 10 and result["phone_summary"]["invalid"] == 1
    assert "No DNS" in result["note"]


def test_bulk_verify_dataframe_reads_the_email_column_and_batch_ids_differ():
    from engine.bulk_verification import BulkVerifier

    verifier = BulkVerifier()
    df = pd.DataFrame({"email_category": ["valid", "valid"], "work_email": ["asha@northwind.example", None],
                       "phone_type": ["mobile", "mobile"], "phone": ["+1 415 555 0101", None]})
    out, stats = verifier.verify_dataframe(df)
    assert out["email_verification_status"].tolist() == ["valid", "invalid"]
    assert out["phone_verification_status"].tolist() == ["valid", "invalid"]
    assert stats["email_column"] == "work_email" and stats["email_results"] == {"valid": 1, "invalid": 1}
    first = verifier.verify_batch(emails=["asha@northwind.example"])["batch_id"]
    second = verifier.verify_batch(emails=["asha@northwind.example"])["batch_id"]
    assert first != second


# ---------------------------------------------------------------------------
# bounces (audit items 37, 45)
# ---------------------------------------------------------------------------

def test_suppression_list_type_spellings_and_unknown_type():
    from engine.bounces import SuppressionList

    suppression = SuppressionList()
    result = suppression.import_from_list(["Asha@Northwind.example", None, " "], "bounces")
    assert result == {"imported": 1, "skipped": 2, "list_type": "bounce"}
    assert suppression.import_from_list(["ravi@northwind.example"], "optout")["imported"] == 1
    assert "error" in suppression.import_from_list(["meera@northwind.example"], "spam_trap")
    assert [e["email"] for e in suppression.export_list("bounce")] == ["asha@northwind.example"]
    assert [e["email"] for e in suppression.export_list("optouts")] == ["ravi@northwind.example"]
    assert suppression.export_list("spam_trap") == [] and len(suppression.export_list("all")) == 2


def test_suppression_blank_email_is_never_stored_or_suppressed():
    from engine.bounces import SuppressionList

    suppression = SuppressionList()
    assert suppression.add_bounce(None) is False and suppression.add_optout("  ") is False
    assert suppression.add_complaint(float("nan")) is False
    assert suppression.get_summary()["total_suppressed"] == 0
    assert suppression.is_suppressed(None) == (False, None)
    assert suppression.is_suppressed("") == (False, None)
    suppression.add_bounce("asha@northwind.example")
    suppression.add_optout("asha@northwind.example")
    summary = suppression.get_summary()
    assert summary["total_suppressed"] == 1 and summary["total_entries"] == 2


def test_suppression_filter_finds_the_email_column():
    from engine.bounces import SuppressionList, check_against_suppression

    suppression = SuppressionList()
    suppression.add_bounce("asha@northwind.example")
    df = pd.DataFrame({"work_email": ["Asha@Northwind.example", "ravi@northwind.example", None]}, index=[5, 5, 6])
    clean, report = suppression.filter_suppressed(df)
    assert clean["work_email"].tolist()[0] == "ravi@northwind.example"
    assert report["suppressed"] == 1 and report["remaining"] == 2
    flagged = check_against_suppression(df, suppression)
    assert flagged["is_suppressed"].tolist() == [True, False, False]
    unchanged, report = suppression.filter_suppressed(pd.DataFrame({"name": ["Asha Verma"]}))
    assert len(unchanged) == 1 and "error" in report
    empty, report = suppression.filter_suppressed(df.head(0))
    assert list(empty.columns) == ["work_email"] and report["suppressed"] == 0


# ---------------------------------------------------------------------------
# ab_testing (audit item 40, and the significance claim)
# ---------------------------------------------------------------------------

def test_ab_conversion_rate_is_never_above_one_without_get_variant():
    from engine.ab_testing import ABTestManager

    manager = ABTestManager()
    manager.create_test("t1", "Demo", [{"id": "A"}, {"id": "B"}])
    for _ in range(3):
        manager.record_result("t1", "A", 1.0, converted=True)
    manager.record_result("t1", "A", 0.0, converted=False)
    stats = manager.get_test_results("t1")["variants"]["A"]
    assert stats["conversion_rate"] == 0.75 and stats["sample_size"] == 4


def test_ab_traffic_split_must_match_the_variants():
    from engine.ab_testing import ABTestManager

    manager = ABTestManager()
    variants = [{"id": "A"}, {"id": "B"}, {"id": "C"}]
    assert "error" in manager.create_test("t2", "Demo", variants, traffic_split=[0.3, 0.3])
    assert "error" in manager.create_test("t2", "Demo", variants, traffic_split=[50, 25, 25])
    assert manager.create_test("t2", "Demo", variants, traffic_split=[0.3, 0.3, 0.4])["status"] == "active"
    seen = {manager.get_variant("t2", f"user-{i}")["variant_id"] for i in range(200)}
    assert seen == {"A", "B", "C"}


def test_ab_same_subject_counts_once_and_unknown_variant_is_refused():
    from engine.ab_testing import ABTestManager

    manager = ABTestManager()
    manager.create_test("t3", "Demo", [{"id": "A"}, {"id": "B"}])
    first = manager.get_variant("t3", "user-1")
    second = manager.get_variant("t3", "user-1")
    assert first["variant_id"] == second["variant_id"]
    assert manager.get_test_results("t3")["total_impressions"] == 1
    assert "error" in manager.record_result("t3", "Z", 1.0)
    assert "error" in manager.record_result("t3", "A", "abc")
    assert manager.get_stats()["total_results_recorded"] == 0
    assert "error" in manager.conclude_test("t3", winner="Z")
    assert manager.get_test_results("t3")["leader"] is None


def test_ab_significance_is_a_two_proportion_z_test():
    from engine.ab_testing import ABTestManager, two_proportion_z_test

    # By hand: pooled rate 0.2, standard error sqrt(0.2 * 0.8 * 0.02) = 0.05657, z = 0.2 / 0.05657
    outcome = two_proportion_z_test(30, 100, 10, 100)
    assert outcome["z"] == pytest.approx(3.5355, abs=1e-3)
    assert outcome["p_value"] == pytest.approx(0.000407, abs=2e-5)

    manager = ABTestManager()
    manager.create_test("t4", "Demo", [{"id": "A"}, {"id": "B"}])
    for i in range(100):
        manager.record_result("t4", "A", 0, converted=i < 30)
        manager.record_result("t4", "B", 0, converted=i < 10)
    result = manager.get_test_results("t4")
    assert result["leader"] == "A" and result["statistically_significant"] is True
    assert result["p_value"] == pytest.approx(0.000407, abs=2e-5)
    assert result["significance"]["test"] == "two_proportion_z_test"
    json.dumps(result, allow_nan=False)


def test_ab_many_samples_alone_do_not_make_a_result_significant():
    from engine.ab_testing import ABTestManager

    manager = ABTestManager()
    manager.create_test("t5", "Demo", [{"id": "A"}, {"id": "B"}])
    for i in range(600):
        manager.get_variant("t5", f"user-{i}")
    for variant in ("A", "B"):
        for i in range(120):
            manager.record_result("t5", variant, 0, converted=i < 12)
    result = manager.get_test_results("t5")
    assert min(v["impressions"] for v in result["variants"].values()) >= 100
    assert result["statistically_significant"] is False
    assert "not statistically significant" in result["recommendation"]

    manager.create_test("t6", "Demo", [{"id": "A"}, {"id": "B"}])
    manager.record_result("t6", "A", 0, converted=True)
    manager.record_result("t6", "B", 0, converted=False)
    small = manager.get_test_results("t6")
    assert small["statistically_significant"] is False and small["p_value"] is None
    assert small["significance"]["enough_data"] is False and "Not enough data" in small["recommendation"]


# ---------------------------------------------------------------------------
# compliance_audit (audit items 41, 43)
# ---------------------------------------------------------------------------

def test_compliance_report_respects_period_days():
    from datetime import datetime, timedelta

    from engine.compliance_audit import ComplianceAuditTrail

    trail = ComplianceAuditTrail()
    old = trail.log_access("admin", "read", "contacts", subject_id="sub_old", fields_accessed="email")
    old["timestamp"] = (datetime.now() - timedelta(days=90)).isoformat()
    trail.log_access("admin", "read", "contacts", subject_id="sub_new", fields_accessed=["email", "phone"])
    trail.log_processing("system", "enrichment", 100, "outreach", "legitimate_interest")
    report = trail.generate_compliance_report(period_days=30)
    assert report["total_events"] == 2
    assert report["unique_data_subjects"] == 1
    assert report["pii_fields_accessed"] == {"email": 1, "phone": 1}
    assert report["all_time_events"] == 3
    everything = trail.generate_compliance_report(period_days=None)
    assert everything["total_events"] == 3 and everything["pii_fields_accessed"]["email"] == 2
    bad = trail.generate_compliance_report(period_days="soon")
    assert "error" in bad and bad["total_events"] == 0
    # a record count that arrives as text is still added up
    trail.log_processing("system", "enrichment", "25", "outreach", "legitimate_interest")
    register = trail.generate_compliance_report(period_days=30)["processing_register"]
    assert register[0]["total_records_processed"] == 125


def test_compliance_retention_uses_the_collection_date():
    from engine.compliance_audit import ComplianceAuditTrail

    trail = ComplianceAuditTrail()
    trail.log_access("admin", "read", "contacts", subject_id="sub_1", collected_at="2020-01-01")
    trail.log_access("admin", "read", "contacts", subject_id="sub_2")
    result = trail.check_retention_compliance(retention_days=365)
    assert result["violations"] == 1 and result["violation_details"][0]["subject_id"] == "sub_1"
    assert result["subjects_without_collection_date"] == 1 and "note" in result
    result = trail.check_retention_compliance(365, collected_dates={"sub_2": "2019-06-01T00:00:00+00:00"})
    assert result["violations"] == 2 and "note" not in result


def test_compliance_subject_history_is_plain_json():
    from engine.compliance_audit import ComplianceAuditTrail

    trail = ComplianceAuditTrail()
    trail.log_access("analyst", "read", "contacts", subject_id="sub_1")
    trail.log_access("admin", "read", "contacts", subject_id="sub_1")
    history = trail.get_subject_history("sub_1")
    json.dumps(history, allow_nan=False)
    assert history["metadata"]["processors"] == ["admin", "analyst"]
    assert history["metadata"]["access_count"] == 2


# ---------------------------------------------------------------------------
# competitor_intel (audit item 42)
# ---------------------------------------------------------------------------

def test_displacement_lists_recorded_users_not_rivals():
    from engine.competitor_intel import CompetitorIntelligence

    intel = CompetitorIntelligence()
    intel.add_competitor("Northwind Demo", "Contoso Demo")
    assert intel.find_displacement_opportunities("Contoso Demo") == []
    intel.add_usage("Fabrikam Demo", "Contoso Demo")
    intel.record_signal("Tailspin Demo", "uses_competitor", data={"competitor": "Contoso Demo"})
    found = intel.find_displacement_opportunities("Contoso Demo")
    assert [o["company"] for o in found] == ["Fabrikam Demo", "Tailspin Demo"]
    assert all(o["using_competitor"] == "Contoso Demo" and o["relationship"] == "uses" for o in found)
    assert "error" in intel.add_competitor("Northwind Demo", "Northwind Demo")
    assert intel.add_bulk_competitors([{"company": "Northwind Demo"}, "junk"]) == {"added": 0, "skipped": 2}
    json.dumps(intel.get_competitive_landscape("Contoso Demo"), allow_nan=False)


# ---------------------------------------------------------------------------
# drift (audit items 43, 46)
# ---------------------------------------------------------------------------

def test_drift_cardinality_only_change_counts_as_drift():
    from engine.drift import DriftDetector

    before = pd.DataFrame({"city": ["Pune", "Delhi", "Agra", "Kochi"]})
    after = pd.DataFrame({"city": ["Pune", "Pune", "Pune", "Pune"]})
    result = DriftDetector().detect_drift_between(before, after)
    assert result["total_issues"] == 1 and result["has_drift"] is True and result["severity"] == "medium"
    same = DriftDetector().detect_drift_between(before, before)
    assert same["has_drift"] is False and same["total_issues"] == 0


def test_drift_baseline_is_the_newest_snapshot():
    from engine.drift import DriftDetector

    detector = DriftDetector()
    detector.capture(pd.DataFrame({"email": ["asha@northwind.example"]}), "first")
    detector.capture(pd.DataFrame({"email": ["asha@northwind.example"], "city": ["Pune"]}), "second")
    current = pd.DataFrame({"email": ["asha@northwind.example"], "city": ["Pune"]})
    result = detector.detect_drift(current)
    assert result["baseline_label"] == "second" and result["has_drift"] is False
    assert detector.detect_drift(current, label="first")["columns_added"] == ["city"]
    assert detector.detect_drift(current, label="no such label")["status"] == "no_baseline"


def test_drift_empty_frame_is_valid_json():
    from engine.drift import DriftDetector

    empty = pd.DataFrame({"email": pd.Series([], dtype=object)})
    detector = DriftDetector()
    json.dumps(detector.capture(empty, "empty").to_dict(), allow_nan=False)
    filled = pd.DataFrame({"email": ["asha@northwind.example"]})
    json.dumps(detector.detect_drift_between(empty, filled), allow_nan=False)


# ---------------------------------------------------------------------------
# consent and cache (audit item 45)
# ---------------------------------------------------------------------------

def test_consent_missing_email_does_not_crash_and_is_not_stored():
    from engine.consent import ConsentManager

    manager = ConsentManager()
    rejected = manager.record_consent(None, "email", "opted_in")
    assert rejected.stored is False and rejected.status == "unknown" and "error" in rejected.to_dict()
    assert manager.record_bulk_opt_in(["Asha@Northwind.example", None, "  "]) == 1
    assert manager.check_consent(None)["can_contact"] is False
    assert manager.get_contact_consents(None) == []
    assert manager.get_stats()["total_records"] == 1


def test_consent_reads_the_email_column_and_blank_rows_are_unknown():
    from engine.consent import ConsentManager

    manager = ConsentManager()
    manager.record_consent("asha@northwind.example", "email", "opted_in")
    manager.record_consent("  ", "email", "opted_in")
    df = pd.DataFrame({"email_category": ["valid", "valid", "valid"],
                       "work_email": ["Asha@Northwind.example", "", None]})
    out = manager.apply_to_dataframe(df)
    assert out["consent_email"].tolist() == ["opted_in", "unknown", "unknown"]
    assert out["can_contact_email"].tolist() == [True, False, False]
    assert len(manager.filter_contactable(df)) == 1
    nobody = manager.filter_contactable(pd.DataFrame({"name": ["Asha Verma"]}))
    assert len(nobody) == 0 and "consent_error" in nobody.attrs


def test_cache_missing_identifier_does_not_crash_or_match():
    from engine.cache import VerificationCache

    cache = VerificationCache()
    assert cache.set("email_verification", None, {"ok": True}) is False
    assert cache.set("email_verification", " ", {"ok": True}) is False
    assert cache.get("email_verification", None) is None and cache.get("email_verification", "") is None
    assert cache.set("email_verification", " Asha@Northwind.example ", {"ok": True}) is True
    assert cache.get("email_verification", "asha@northwind.example") == {"ok": True}
    assert cache.bulk_get("email_verification", ["asha@northwind.example", None])[1] == [None]
    assert cache.get_stats()["total_entries"] == 1


# ---------------------------------------------------------------------------
# Honest labels: compliance_docs, ai_quality_rules, enrichment_credits
# ---------------------------------------------------------------------------

def test_compliance_docs_do_not_state_controls_as_implemented():
    from engine.compliance_docs import ComplianceDocGenerator

    generator = ComplianceDocGenerator()
    controls = generator.generate_security_controls()
    assert controls["simulated"] is True and controls["note"]
    assert "Type II" not in controls["framework"] and "not mapped" in controls["framework"]
    assert all(c["status"] == "not_assessed" for c in controls["controls"])
    text = json.dumps(controls)
    for claim in ("Immutable audit log", "API key rotation", "Automated deletion propagation"):
        assert claim not in text
    assert controls["total_controls"] == 12 and len(controls["categories"]) == 6

    policy = generator.generate_privacy_policy("Northwind Demo", jurisdictions=["GDPR"])
    assert policy["simulated"] is True and policy["status"] == "draft_template"
    policy_text = json.dumps(policy)
    assert "We implement" not in policy_text and "We do not sell" not in policy_text
    assert [s["title"] for s in policy["sections"]][-1] == "GDPR-Specific Provisions"
    dpa = generator.generate_data_processing_agreement("Northwind Demo", "Contoso Demo")
    assert dpa["simulated"] is True and len(dpa["sections"]) == 8
    assert generator.get_stats()["document_types"] == [
        "security_controls", "privacy_policy", "data_processing_agreement"]


def test_quality_rules_say_statistics_and_skip_columns_about_emails():
    from engine.ai_quality_rules import AIQualityRuleGenerator

    df = pd.DataFrame({
        "email": [f"user{i}@northwind.example" for i in range(10)],
        "email_category": ["valid"] * 8 + ["risky", "invalid"],
        "is_customer": [True, False] * 5,
    })
    result = AIQualityRuleGenerator().generate_rules(df)
    by_type = {(r.get("column"), r["rule_type"]) for r in result["rules"]}
    assert ("email", "email_format") in by_type
    assert ("email_category", "email_format") not in by_type
    assert ("is_customer", "range") not in by_type
    assert result["method"] == "statistics" and "not a measured probability" in result["note"]


def test_quality_anomalies_report_an_almost_empty_column():
    from engine.ai_quality_rules import AIQualityRuleGenerator

    df = pd.DataFrame({"phone": ["+1 415 555 0101", None, None, None, None, None, None, None]})
    result = AIQualityRuleGenerator().detect_anomalies(df)
    assert [a["type"] for a in result["anomalies"]] == ["high_null_rate"]
    assert result["severity_distribution"]["high"] == 1 and result["method"] == "statistics"
    json.dumps(result, allow_nan=False)


def test_enrichment_credits_have_no_made_up_prices():
    from engine.enrichment_credits import EnrichmentCreditTracker

    tracker = EnrichmentCreditTracker(budget_limit=10)
    assert all(rate == 0 for rate in tracker.provider_costs.values())
    unknown = tracker.record_usage("northwind_api", records=10)
    assert unknown["cost"] == 0 and unknown["price_known"] is False and "note" in unknown
    assert tracker.check_budget("northwind_api", 10)["price_known"] is False
    assert tracker.get_cost_per_record() == {"northwind_api": None}

    assert tracker.set_provider_cost("northwind_api", 0.02) is True
    priced = tracker.record_usage("northwind_api", records="10")
    assert priced["cost"] == pytest.approx(0.2) and priced["price_known"] is True
    assert tracker.check_budget("northwind_api", 1000)["allowed"] is False
    assert tracker.record_usage("northwind_api", records="many")["recorded"] is False
    assert tracker.set_budget("lots") is False and tracker.budget_limit == 10
    summary = tracker.get_summary()
    assert summary["total_spent"] == pytest.approx(0.2) and summary["unpriced_records"] == 10
    assert summary["total_records_enriched"] == 20
    json.dumps(summary, allow_nan=False)


# ---------------------------------------------------------------------------
# Not in the audit: enrichment_history, cross_device, dedup_stats
# ---------------------------------------------------------------------------

def test_enrichment_history_field_given_as_text_is_one_field():
    from engine.enrichment_history import EnrichmentHistory

    history = EnrichmentHistory()
    history.record_enrichment("rec_001", "northwind_api", "company", confidence="0.8")
    history.record_enrichment("rec_002", "northwind_api", None, confidence=None)
    assert history.get_field_enrichment_counts() == {"company": 1}
    stats = history.get_stats()
    assert stats["provider_stats"]["northwind_api"]["total_fields_enriched"] == 1
    assert stats["provider_stats"]["northwind_api"]["avg_confidence"] == 0.8
    json.dumps(stats, allow_nan=False)


def test_cross_device_missing_identifiers_never_link_two_people():
    from engine.cross_device import CrossDeviceStitcher

    stitcher = CrossDeviceStitcher()
    assert stitcher.stitch(None, "email", "device-1", "device")["action"] == "rejected"
    assert stitcher.stitch(float("nan"), "email", "device-2", "device")["action"] == "rejected"
    assert stitcher.record_identifier("  ", "email")["action"] == "rejected"
    stitcher.record_identifier("device-1", "device")
    stitcher.record_identifier("device-2", "device")
    assert stitcher.get_stats()["total_identities"] == 2

    stitcher.stitch("Asha@Northwind.example", "email", "device-1", "device")
    found = stitcher.resolve("asha@northwind.example", "email")
    assert found["found"] is True and found["identity"]["identifiers"]["device"] == ["device-1"]
    assert stitcher.resolve(None, "email")["found"] is False


def test_dedup_analysis_counts_contact_columns_not_label_columns():
    from engine.dedup_stats import DedupStats

    df = pd.DataFrame({
        "email": ["asha@northwind.example", "Asha@Northwind.example ", "", None, "ravi@contoso.example"],
        "email_category": ["valid", "valid", "invalid", "invalid", "valid"],
        "phone": ["+1 415 555 0101", "+1 415 555 0102", "", "", "+1 415 555 0103"],
        "phone_valid": [True, True, False, False, True],
    })
    result = DedupStats().analyze_duplicates(df)
    assert result["field_duplicates"] == {"email": {"duplicates": 1, "rate": 0.3333}}
    assert result["key_columns_checked"] == ["email", "phone"]
    json.dumps(result, allow_nan=False)

    lists = pd.DataFrame({"email": ["asha@northwind.example"] * 2, "tags": [["a"], ["a"]]})
    assert DedupStats().analyze_duplicates(lists)["exact_duplicates"] == 1


def test_persona_report_counts_classified_records():
    from engine.buyer_persona import classify_personas_in_df

    df = pd.DataFrame({"title": ["Chief Executive Officer", "", None, "Beekeeper"]})
    out, report = classify_personas_in_df(df)
    assert out["buyer_persona"].tolist()[1:] == ["unknown", "unknown", "other"]
    assert report["records_processed"] == 4 and report["total_classified"] == 1
