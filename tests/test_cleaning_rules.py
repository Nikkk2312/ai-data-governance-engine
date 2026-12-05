"""The cleaning rules, checked on small inputs with known answers. Runs offline (see conftest.py)."""

import json

import pandas as pd
import pytest

from engine import columns as cols
from engine.audit import AuditLog
from engine.config import ConfigError, load_config
from engine.dedupe import deduplicate
from engine.enrich import (
    TECH_SIGNATURES,
    check_domain_liveness,
    detect_tech_stack,
    enrich_dataframe,
    enrich_single_domain,
)
from engine.health import compute_health_score
from engine.normalize import (
    canonicalize_domain,
    clean_company_name,
    country_from_email_tld,
    normalize_country,
    normalize_dataframe,
    normalize_job_title,
    proper_case_name,
)
from engine.phone import normalize_phone, normalize_phones_in_dataframe, region_for_country
from engine.scoring import score_dataset, score_record
from engine.title_standardization import classify_title, standardize_title
from engine.validate import (
    check_dmarc_spf_dkim,
    check_mx_records,
    is_reserved_domain,
    validate_dataframe,
    validate_email_full,
)

CONFIG = load_config()


# ---- job titles ---------------------------------------------------------------------

@pytest.mark.parametrize("raw, expected", [
    ("VP Sales", "Vice President of Sales"),
    ("vp sales", "Vice President of Sales"),
    ("Vice President of Sales", "Vice President of Sales"),
    ("Sr. Mgr Marketing", "Senior Marketing Manager"),
    ("Senior Marketing Manager", "Senior Marketing Manager"),
    ("Dir. of Eng", "Director of Engineering"),
    ("CEO", "Chief Executive Officer"),
    ("CMO", "Chief Marketing Officer"),
    ("CTO", "Chief Technology Officer"),
    ("sales rep", "Sales Representative"),
    ("  account   executive ", "Account Executive"),
    ("SVP, Engineering", "Senior Vice President of Engineering"),
    ("Founder & CEO", "Founder & Chief Executive Officer"),
    ("VP of IT", "Vice President of IT"),
    ("Sr Software Engineer II", "Senior Software Engineer II"),
])
def test_job_titles_written_many_ways_come_out_one_way(raw, expected):
    assert normalize_job_title(raw) == expected


def test_blank_titles_stay_blank():
    assert normalize_job_title("") is None
    assert normalize_job_title(None) is None
    assert standardize_title(None)["standardized"] == ""


@pytest.mark.parametrize("title, seniority, department", [
    ("VP Sales", "vp", "sales"),
    ("Sr. Mgr Marketing", "manager", "marketing"),
    ("Dir. of Eng", "director", "engineering"),
    ("CEO", "c_level", "executive"),
    ("Marketing Coordinator", "junior", "marketing"),
    ("Account Executive", "mid", "sales"),
    ("Head of Growth", "director", "marketing"),
])
def test_title_seniority_and_department(title, seniority, department):
    assert classify_title(title) == {"seniority": seniority, "department": department}


def test_a_title_the_rules_do_not_know_is_not_given_a_made_up_rank():
    result = standardize_title("xyzzy")
    assert result["standardized"] == "Xyzzy"
    assert result["department"] == "other"


# ---- names, companies, countries, domains -------------------------------------------

def test_name_casing():
    assert [proper_case_name(n) for n in ["ASHA", "asha", "o'neil", "jean-luc", "DeShawn"]] == \
        ["Asha", "Asha", "O'Neil", "Jean-Luc", "DeShawn"]


def test_company_suffixes_are_dropped_for_matching():
    assert [clean_company_name(n) for n in ["Northwind Demo Inc.", " Northwind Demo LLC ", "BluePeak Sample Ltd."]] == \
        ["Northwind Demo", "Northwind Demo", "BluePeak Sample"]


@pytest.mark.parametrize("raw, expected", [
    ("US", "United States"), ("USA", "United States"), ("u.s.a.", "United States"),
    ("United States", "United States"), ("uk", "United Kingdom"), ("gb", "United Kingdom"),
    ("U.K.", "United Kingdom"), ("DE", "Germany"), ("Deutschland", "Germany"), ("Italy", "Italy"),
])
def test_countries_written_many_ways_come_out_one_way(raw, expected):
    assert normalize_country(raw) == expected


def test_an_unknown_country_is_kept_not_guessed():
    assert normalize_country("Atlantis") == "Atlantis"
    assert normalize_country("") is None


def test_country_from_email_ending_only_for_country_endings():
    assert country_from_email_tld("a@x.de") == "Germany"
    assert country_from_email_tld("a@x.co.uk") == "United Kingdom"
    assert country_from_email_tld("a@x.com") is None


def test_website_to_bare_domain():
    assert canonicalize_domain("https://www.northwind-demo.example/about") == "northwind-demo.example"
    assert canonicalize_domain("www.northwind-demo.example?utm_source=x") == "northwind-demo.example"
    assert canonicalize_domain("not a domain") is None
    assert canonicalize_domain("someone@x.example") is None


def test_normalize_keeps_the_original_columns_and_is_safe_to_run_twice():
    df = pd.DataFrame({"first_name": ["ASHA"], "email": [" Asha@X.EXAMPLE "], "company": ["X Co Ltd."],
                       "website": ["https://www.x.example/a"], "title": ["vp sales"], "country": ["uk"]})
    once = normalize_dataframe(df.copy(), CONFIG)
    twice = normalize_dataframe(once.copy(), CONFIG)
    assert once.loc[0, "email"] == "Asha@X.EXAMPLE"         # only the outer spaces are trimmed
    assert once.loc[0, "company"] == "X Co Ltd."
    assert once.loc[0, "email_normalized"] == "asha@x.example"
    assert once.loc[0, "company_clean"] == "X Co"
    assert once.loc[0, "title_standardized"] == "Vice President of Sales"
    assert once.loc[0, "country"] == "United Kingdom"
    assert list(twice.columns) == list(once.columns)       # no "_normalized_normalized" columns
    assert twice.loc[0].to_dict() == once.loc[0].to_dict()


# ---- phones -------------------------------------------------------------------------

@pytest.mark.parametrize("raw, region, expected", [
    ("+1 415 555 0101", "US", "+14155550101"),
    ("(415) 555-0101", "US", "+14155550101"),
    ("5125550199", "US", "+15125550199"),
    ("+44 20 7946 0958", "US", "+442079460958"),     # a country code in the number wins
    ("020 7946 0958", "GB", "+442079460958"),
    ("415-555-0101 ext 22", "US", "+14155550101"),
])
def test_phone_to_e164(raw, region, expected):
    result = normalize_phone(raw, region)
    assert result["is_valid"] is True
    assert result["e164"] == expected


@pytest.mark.parametrize("raw", ["12345", "not a phone", "", None])
def test_bad_phone_is_marked_invalid_not_invented(raw):
    result = normalize_phone(raw, "US")
    assert result["is_valid"] is False
    assert result["e164"] is None


def test_national_numbers_are_read_with_the_record_country():
    df = pd.DataFrame({"phone": ["020 7946 0958", "(415) 555-0101", ""], "country": ["United Kingdom", "US", "US"]})
    out = normalize_phones_in_dataframe(df)
    assert out["phone_e164"].tolist()[:2] == ["+442079460958", "+14155550101"]
    assert out.attrs["phone"]["numbers_found"] == 2
    assert out.attrs["phone"]["valid"] == 2
    assert out.loc[0, "phone"] == "020 7946 0958"            # the original stays


def test_region_for_country():
    assert [region_for_country(c) for c in ["United States", "uk", "India", "Atlantis", None]] == \
        ["US", "GB", "IN", None, None]


# ---- email checks with no network ---------------------------------------------------

def test_reserved_test_domains_are_never_looked_up():
    assert [is_reserved_domain(d) for d in ["x.example", "example.com", "foo.test", "a.invalid", "gmail.com"]] == \
        [True, True, True, True, False]
    assert check_mx_records("x.example")["status"] == "reserved"
    assert check_domain_liveness("x.example")["status"] == "reserved"


@pytest.mark.parametrize("email, category", [
    ("asha@northwind-demo.example", "unknown"),
    ("info@bluepeak-sample.example", "role-based"),
    ("finn@mailinator.com", "disposable"),
    ("not-an-email", "invalid"),
    (None, "missing"),
])
def test_email_categories(email, category):
    assert validate_email_full(email, skip_smtp=True)["category"] == category


@pytest.mark.parametrize("email, ok", [
    ("asha@northwind-demo.example", True), ("o'brien@x.example", True), ("a.b+tag@mail.x.co.uk", True),
    ("john@x..example", False), (".john@x.example", False), ("john.@x.example", False),
    ("jo..hn@x.example", False), ("john@-x.example", False), ("john@x", False), ("jo hn@x.example", False),
    ("a@b@x.example", False), ("john@x.example.", False), ("", False), (None, False),
])
def test_one_email_shape_for_validation_and_scoring(email, ok):
    # Regression: scoring had its own looser pattern and passed "john@x..example" as well formed
    # while validation called it invalid.
    assert cols.is_email_syntax(email) is ok
    category = validate_email_full(email, skip_smtp=True)["category"]
    assert category != "invalid" if ok else category in ("invalid", "missing")
    if email:
        row = pd.Series({"email": email, "first_name": "Asha", "last_name": "Verma", "company": "X"})
        result = score_record(row, {"consistency": {"weight": 1.0, "checks": ["email_format"]}})
        assert (result["consistency"] == 1.0) is ok


def test_validation_note_says_why_example_domains_are_unknown():
    df = pd.DataFrame({"email": ["asha@northwind-demo.example", "ben@bluepeak-sample.example"]})
    note = validate_dataframe(df, AuditLog()).attrs["validation"]["note"]
    assert "2 example or test domains are never looked up" in note


def test_when_dns_cannot_be_reached_addresses_are_unknown_not_invalid():
    # Regression: a laptop with no network used to mark every address as failed.
    result = validate_email_full("someone@a-real-looking-domain.com", skip_smtp=True)
    assert result["category"] == "unknown"
    assert result["deliverability_score"] == 0.5
    assert "DNS could not be reached" in result["note"]


def test_email_security_says_not_checked_when_dns_is_down():
    # Regression: this used to answer checked=True with "no SPF, no DMARC".
    result = check_dmarc_spf_dkim("a-real-looking-domain.com")
    assert result["checked"] is False
    assert "not checked" in result["dkim_note"]


def test_validate_dataframe_offline_explains_itself():
    df = pd.DataFrame({"email": ["asha@northwind-demo.example", "finn@mailinator.com", "not-an-email", None,
                                 "x@a-real-looking-domain.com"]})
    out = validate_dataframe(df, AuditLog())
    assert out["email_category"].tolist() == ["unknown", "disposable", "invalid", "missing", "unknown"]
    assert out.attrs["validation"]["dns"] == "unreachable"
    assert "not invalid" in out.attrs["validation"]["note"]
    assert len(out) == 5


# ---- enrichment ---------------------------------------------------------------------

@pytest.mark.parametrize("host", ["127.0.0.1", "169.254.169.254", "10.0.0.5", "192.168.1.1"])
def test_private_addresses_are_refused(host):
    # The server must never be talked into fetching pages from its own network.
    assert check_domain_liveness(host)["status"] == "private"


def test_enrichment_with_only_test_domains_looks_nothing_up_and_says_why():
    df = pd.DataFrame({"email": ["a@x.example", "b@y.example"], "company": ["X Co", "Y Co"],
                       "website": ["x.example", "y.example"]})
    out = enrich_dataframe(df, AuditLog())
    summary = out.attrs["enrichment"]
    assert summary["domains_checked"] == 0
    assert summary["reserved"] == 2
    assert "example or test domain" in summary["note"]
    assert len(out) == 2


def test_enrichment_never_overwrites_a_value_the_list_already_has():
    df = pd.DataFrame({"email": ["a@x.example"], "website": ["x.example"], "founded_year": [1999],
                       "tech_stack": ["in-house"]})
    out = enrich_dataframe(df, AuditLog())
    assert out.loc[0, "founded_year"] == 1999
    assert out.loc[0, "tech_stack"] == "in-house"


def test_enrich_single_domain_offline_reports_the_failure():
    assert enrich_single_domain("x.example")["status"] == "reserved"
    assert enrich_single_domain("a-real-looking-domain.com")["status"] == "error"


def test_tech_detection_reads_page_source_and_headers():
    html = '<script src="https://cdn.shopify.com/x.js"></script><script src="https://www.googletagmanager.com/gtm.js"></script>'
    found = detect_tech_stack(html, {"server": "cloudflare"})
    assert {"Shopify", "Google Tag Manager", "Cloudflare"} <= set(found)
    assert detect_tech_stack("<html><body>plain page</body></html>", {}) == []


def test_tech_signature_counts_match_the_readme():
    assert len(TECH_SIGNATURES) >= 180                                   # technologies
    assert sum(len(v) for v in TECH_SIGNATURES.values()) >= 300          # signature strings


# ---- duplicates ---------------------------------------------------------------------

def people(*rows):
    return pd.DataFrame(rows, columns=["first_name", "last_name", "email", "company", "phone"])


def run_dedupe(df):
    df = normalize_dataframe(df, CONFIG)
    df = normalize_phones_in_dataframe(df)
    return deduplicate(df, CONFIG, audit=AuditLog())


def test_same_email_in_different_spellings_is_one_person():
    out, stats = run_dedupe(people(
        ("Asha", "Verma", "asha.verma@northwind-demo.example", "Northwind Demo Inc.", "+1 415 555 0101"),
        ("ASHA", "VERMA", "Asha.Verma@Northwind-Demo.example", "Northwind Demo", ""),
        ("asha", "verma", "asha.verma+news@northwind-demo.example", " Northwind Demo LLC ", "(415) 555-0101"),
    ))
    assert len(out) == 1
    assert stats["records_merged"] == 2
    assert int(out.loc[0, "merged_records"]) == 3
    assert out.loc[0, "phone_e164"] == "+14155550101"


def test_similar_names_with_different_emails_merge_only_when_the_phone_matches():
    out, stats = run_dedupe(people(
        ("Ben", "Okafor", "ben.okafor@northwind-demo.example", "Northwind Demo Inc.", "+1 415 555 0102"),
        ("Benn", "Okafor", "b.okafor@northwind-demo.example", "Northwind Demo", "+1 415 555 0102"),
    ))
    assert len(out) == 1
    assert stats["fuzzy_auto_merged"] == 1
    assert "b.okafor@northwind-demo.example" in str(out.loc[0, "alt_emails"])   # the other address is kept


def test_similar_names_with_different_emails_and_phones_wait_for_a_person():
    # Regression: two colleagues called Hana Kim and Hanna Kim used to be merged automatically.
    out, stats = run_dedupe(people(
        ("Hana", "Kim", "hana.kim@lakeside-test.example", "Lakeside Test Co", "+1 512 555 0188"),
        ("Hanna", "Kim", "h.kim@lakeside-test.example", "Lakeside Test Co", "+1 512 555 0189"),
    ))
    assert len(out) == 2
    assert stats["records_merged"] == 0
    assert stats["fuzzy_sent_to_review"] == 1
    pair = stats["review_queue"][0]
    assert "email addresses differ" in pair["reason"]
    assert {pair["record_a"]["first_name"], pair["record_b"]["first_name"]} == {"Hana", "Hanna"}


def test_different_people_at_one_company_are_left_alone():
    out, stats = run_dedupe(people(
        ("Hana", "Kim", "hana.kim@lakeside-test.example", "Lakeside Test Co", "+1 512 555 0188"),
        ("Ivan", "Petrov", "ivan.petrov@lakeside-test.example", "Lakeside Test Co", "+1 512 555 0177"),
    ))
    assert len(out) == 2
    assert stats["fuzzy_duplicate_pairs"] == 0


def test_records_without_email_are_never_merged_just_for_being_blank():
    out, stats = run_dedupe(people(
        ("Dev", "Patel", None, "BluePeak Sample", ""),
        ("Carla", "Diaz", None, "BluePeak Sample", ""),
        ("Eve", "Stone", "", "Other Co", ""),
    ))
    assert len(out) == 3
    assert stats["records_merged"] == 0


def test_the_survivor_is_filled_from_its_copies_and_nothing_is_invented():
    out, stats = run_dedupe(people(
        ("Asha", "Verma", "asha@x.example", "", ""),
        ("Asha", "Verma", "asha@x.example", "X Co", "+1 415 555 0101"),
    ))
    assert len(out) == 1
    assert out.loc[0, "company"] == "X Co"
    assert out.loc[0, "phone"] == "+1 415 555 0101"


def test_dedupe_twice_changes_nothing_the_second_time():
    df = people(
        ("Asha", "Verma", "asha@x.example", "X Co", ""),
        ("ASHA", "VERMA", "ASHA@x.example", "X Co", ""),
        ("Ben", "Okafor", "ben@x.example", "X Co", ""),
    )
    once, _ = run_dedupe(df)
    twice, stats = deduplicate(once.copy(), CONFIG, audit=AuditLog())
    assert len(once) == len(twice) == 2
    assert stats["records_merged"] == 0


# ---- scores -------------------------------------------------------------------------

def scored(record):
    return score_dataset(pd.DataFrame([record]), CONFIG).loc[0]


FULL = {"email": "asha@x.example", "first_name": "Asha", "last_name": "Verma", "company": "X Co",
        "website": "x.example", "phone": "+14155550101", "title": "VP Sales", "industry": "Software",
        "city": "Austin", "country": "United States"}


def test_scores_are_between_0_and_1_and_the_composite_follows_the_weights():
    row = scored(FULL)
    weights = {name: CONFIG["scoring"]["rubric"][name]["weight"] for name in
               ("completeness", "consistency", "connectedness", "currentness")}
    expected = sum(float(row[name]) * weight for name, weight in weights.items())
    assert float(row["composite"]) == pytest.approx(expected, abs=0.001)
    for name in list(weights) + ["composite"]:
        assert 0.0 <= float(row[name]) <= 1.0


def test_tiers_follow_the_documented_cut_offs():
    tiers = CONFIG["scoring"]["tiers"]
    assert (tiers["ai_ready"]["min_score"], tiers["needs_work"]["min_score"]) == (0.80, 0.50)
    full = scored({**FULL, "last_modified": pd.Timestamp.now().strftime("%Y-%m-%d")})
    assert full["tier"] == "AI-Ready" and float(full["composite"]) >= 0.80
    sparse = scored({"email": "not-an-email"})
    assert sparse["tier"] == "Not AI-Ready" and float(sparse["composite"]) < 0.50


def test_unverified_is_neutral_and_failed_verification_costs_points():
    # Regression: "could not check" used to be scored the same as "checked and failed".
    not_checked = scored(FULL)
    failed = scored({**FULL, "email_category": "invalid"})
    verified = scored({**FULL, "email_category": "valid"})
    assert float(failed["connectedness"]) < float(not_checked["connectedness"]) < float(verified["connectedness"])
    assert "not verified yet" in not_checked["score_reasons"]
    assert "failed verification" in failed["score_reasons"]


def test_missing_fields_are_named_in_the_reasons():
    row = scored({"email": "asha@x.example", "first_name": "Asha"})
    assert "missing" in row["score_reasons"]
    assert float(row["completeness"]) < 0.5


def test_a_record_with_no_email_is_not_said_to_have_failed_verification():
    row = scored({**FULL, "email": None, "email_category": "missing"})
    assert "no email address to verify" in row["score_reasons"]
    assert "failed verification" not in row["score_reasons"]


def test_old_records_score_lower_on_currentness():
    fresh = scored({**FULL, "last_modified": pd.Timestamp.now().strftime("%Y-%m-%d")})
    old = scored({**FULL, "last_modified": (pd.Timestamp.now() - pd.Timedelta(days=400)).strftime("%Y-%m-%d")})
    assert float(fresh["currentness"]) == 1.0
    assert float(old["currentness"]) == 0.0
    assert "stale" in old["score_reasons"]


# ---- health -------------------------------------------------------------------------

def test_health_parts_that_were_not_measured_are_none_not_zero():
    # Regression: unmeasured parts used to count as 0 and drag the score down.
    health = compute_health_score(pd.DataFrame({"email": ["a@x.example", "b@x.example"], "first_name": ["A", "B"]}))
    assert health["validity"] is None and health["freshness"] is None and health["compliance"] is None
    assert set(health["not_measured"]) == {"validity", "freshness", "compliance"}
    assert health["measured"] == ["completeness", "uniqueness"]
    assert health["overall"] == 100.0
    json.dumps(health)    # plain Python numbers only


def test_health_counts_blank_cells_and_repeated_emails():
    df = pd.DataFrame({"email": ["a@x.example", "a@x.example", "b@x.example", None],
                       "first_name": ["A", "A", None, None]})
    health = compute_health_score(df)
    assert health["completeness"] == pytest.approx(62.5)
    assert health["uniqueness"] < 100


# ---- configuration ------------------------------------------------------------------

def test_config_has_every_section_without_any_file_given():
    assert {"normalization", "deduplication", "scoring", "icp", "compliance", "health"} <= set(CONFIG)
    assert CONFIG["deduplication"]["fuzzy"]["auto_merge_threshold"] == 92
    assert CONFIG["deduplication"]["fuzzy"]["review_threshold"] == 75


def test_a_partial_config_file_only_overrides_what_it_names(tmp_path):
    path = tmp_path / "mine.yaml"
    path.write_text("deduplication:\n  fuzzy:\n    auto_merge_threshold: 97\n", encoding="utf-8")
    config = load_config(path)
    assert config["deduplication"]["fuzzy"]["auto_merge_threshold"] == 97
    assert config["deduplication"]["fuzzy"]["review_threshold"] == 75
    assert "scoring" in config


def test_config_problems_are_reported_in_plain_words(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.yaml")
    broken = tmp_path / "broken.yaml"
    broken.write_text("deduplication: [1, 2\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="not valid YAML"):
        load_config(broken)
    broken.write_text("- a\n- list\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="key: value"):
        load_config(broken)
