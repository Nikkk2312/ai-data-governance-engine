"""Duplicate matching on worst-case lists: bounded time and memory, and nothing dropped quietly.

Regression: 20,000 rows from 25 companies with near-identical names used more
than 1 GB of memory and did not finish in five minutes. Every compared pair was
kept in a set, every cell was read through pandas, each automatic merge was
stored as its own set, and the review queue had no upper limit.

The lists here are scaled-down copies of that shape. All names and domains are
made up.
"""

import io
import random
import time
import tracemalloc

import pandas as pd
from rapidfuzz import fuzz

from engine import dedupe
from engine.dedupe import DEFAULT_MAX_REVIEW_PAIRS, deduplicate, limit_notes


def crowded_list(people_per_company: int, companies: int = 1, first_number: int = 10) -> pd.DataFrame:
    """People at a few companies whose names differ only in a trailing number.

    Every email is different, so no pair may be merged without asking: nearly
    every pair inside a company lands in the gray zone.
    """
    rows = []
    for company in range(companies):
        domain = f"crowded{company}-demo.example"
        for person in range(first_number, first_number + people_per_company):
            rows.append({
                "first_name": "Asha",
                "last_name": f"Verma{person}",
                "email": f"asha.verma{person}@{domain}",
                "company": f"Crowded {company} Demo",
                "domain_canonical": domain,
                "title": "Manager",
            })
    return pd.DataFrame(rows)


def rows_in_queue(stats: dict) -> set[str]:
    return {record["email"] for pair in stats["review_queue"] for record in (pair["record_a"], pair["record_b"])}


# ---- the scaled-down worst case -------------------------------------------------------

def test_worst_case_list_finishes_in_bounded_time():
    # 3 companies, 500 people each: 374,250 pairs to compare, every one of them unclear.
    # Measured on one laptop: about 0.5 seconds now, more than a minute before the fix.
    crowded = crowded_list(500, companies=3, first_number=100)

    started = time.perf_counter()
    cleaned, stats = deduplicate(crowded, {})
    elapsed = time.perf_counter() - started
    assert elapsed < 20, f"took {elapsed:.1f}s"

    # size bound: the queue stops at the limit and the rest is counted, not hidden
    assert stats["fuzzy_duplicate_pairs"] == 374_250
    assert len(stats["review_queue"]) == DEFAULT_MAX_REVIEW_PAIRS == stats["fuzzy_sent_to_review"]
    assert stats["review_pairs_not_listed"] == 374_250 - DEFAULT_MAX_REVIEW_PAIRS
    # nothing was merged without asking and no record went missing
    assert stats["records_merged"] == 0 and len(cleaned) == len(crowded) == 1500
    assert sorted(cleaned["email"]) == sorted(crowded["email"])


def test_worst_case_list_stays_small_in_memory():
    # 2 companies, 300 people each: 89,700 unclear pairs.
    # Measured: a peak of about 4 MB now, more than 100 MB before the fix.
    crowded = crowded_list(300, companies=2, first_number=100)

    tracemalloc.start()
    try:
        _, stats = deduplicate(crowded, {})
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert stats["fuzzy_duplicate_pairs"] == 89_700
    assert peak < 25 * 1024 * 1024, f"peak memory {peak / 1e6:.0f} MB"


def test_a_full_queue_is_said_in_plain_words():
    _, stats = deduplicate(crowded_list(80), {})          # 3,160 unclear pairs, limit 2,000
    assert len(stats["review_queue"]) == 2000
    assert stats["review_pairs_not_listed"] == 1160
    (note,) = limit_notes(stats)
    assert "at most 2,000" in note and "1,160 more" in note and "kept, not merged" in note

    _, small = deduplicate(crowded_list(20), {})          # 190 pairs: under the limit
    assert len(small["review_queue"]) == 190 and small["review_pairs_not_listed"] == 0
    assert limit_notes(small) == []


def test_the_limit_changes_what_is_listed_never_what_is_merged():
    # one company; half the people have a second record with no email, which merges
    people = crowded_list(40)
    copies = people.head(20).assign(email=None, title=None)
    listing = pd.concat([people, copies], ignore_index=True)

    everything, full = deduplicate(listing, {"deduplication": {"fuzzy": {"max_review_pairs": 10**9}}})
    limited, short = deduplicate(listing, {"deduplication": {"fuzzy": {"max_review_pairs": 5}}})

    assert full["records_merged"] == short["records_merged"] == 20
    pd.testing.assert_frame_equal(everything, limited)
    assert len(short["review_queue"]) == 5
    assert short["review_queue"] == full["review_queue"][:5]
    assert short["review_pairs_not_listed"] == len(full["review_queue"]) - 5
    # the queue asks about two different people every time, never about a person and their own copy
    for pair in full["review_queue"]:
        assert pair["record_a"]["last_name"] != pair["record_b"]["last_name"]


def test_limit_of_zero_and_a_bad_limit():
    listing = crowded_list(12)                              # 66 unclear pairs
    cleaned, off = deduplicate(listing, {"deduplication": {"fuzzy": {"max_review_pairs": 0}}})
    assert off["review_queue"] == [] and off["review_pairs_not_listed"] == 66 and len(cleaned) == 12

    _, fallback = deduplicate(listing, {"deduplication": {"fuzzy": {"max_review_pairs": "many"}}})
    assert fallback["max_review_pairs"] == DEFAULT_MAX_REVIEW_PAIRS and len(fallback["review_queue"]) == 66


# ---- very large groups ----------------------------------------------------------------

def distinct_names(count: int, seed: int = 11) -> list[tuple[str, str]]:
    """Made-up names that all start with the same two letters and are not similar to each other."""
    rng = random.Random(seed)
    letters = "abcdefghijklmnopqrstuvwxyz"
    kept: list[tuple[str, str]] = []
    while len(kept) < count:
        first = "ma" + "".join(rng.choice(letters) for _ in range(7))
        last = "".join(rng.choice(letters) for _ in range(7))
        name = f"{first} {last}"
        if all(fuzz.token_sort_ratio(name, f"{f} {l}") < 70 for f, l in kept):
            kept.append((first, last))
    return kept


def test_a_group_over_the_block_size_is_compared_in_parts_in_name_order(monkeypatch):
    monkeypatch.setattr(dedupe, "MAX_BLOCK_SIZE", 50)
    names = distinct_names(150)
    originals = [{"first_name": f.title(), "last_name": l.title(), "email": f"{f}.{l}@bigfirm-demo.example",
                  "company": "Bigfirm Demo", "domain_canonical": "bigfirm-demo.example"} for f, l in names]
    # the second copy of each person has no email and sits 150 rows away from the first
    copies = [{**row, "email": None} for row in originals]
    listing = pd.DataFrame(originals + copies)

    blocks, split = dedupe._split_large_blocks({"domain::bigfirm-demo.example": list(range(300))},
                                               [f"{f} {l}" for f, l in names] * 2)
    assert split == 1 and len(blocks) == 6 and all(len(block) == 50 for block in blocks)
    assert sorted(idx for block in blocks for idx in block) == list(range(300))   # every record is in one part

    cleaned, stats = deduplicate(listing, {})
    assert stats["large_groups_split"] == 1
    assert stats["fuzzy_auto_merged"] == 150 and stats["records_merged"] == 150 and len(cleaned) == 150
    assert cleaned["email"].notna().all()                   # each survivor kept the filled email
    (note,) = limit_notes(stats)
    assert "1 company group had more than 50 records" in note and "compared in parts" in note


def test_a_group_at_the_block_size_is_left_whole():
    blocks, split = dedupe._split_large_blocks({"domain::x.example": list(range(dedupe.MAX_BLOCK_SIZE))},
                                               ["same name"] * dedupe.MAX_BLOCK_SIZE)
    assert split == 0 and len(blocks) == 1 and len(blocks[0]) == dedupe.MAX_BLOCK_SIZE


# ---- the pair bookkeeping that replaced the stored sets --------------------------------

def test_a_pair_that_shares_two_blocks_is_compared_once():
    # same email and same domain, but the exact-match key is another column
    listing = pd.DataFrame([
        {"crm_id": "A1", "first_name": "Asha", "last_name": "Verma", "email": "asha@northwind-demo.example"},
        {"crm_id": "B2", "first_name": "Asha", "last_name": "Verme", "email": "asha@northwind-demo.example"},
    ])
    cleaned, stats = deduplicate(listing, {"deduplication": {"exact_match_fields": ["crm_id"]}})
    assert stats["exact_duplicate_clusters"] == 0
    assert stats["fuzzy_duplicate_pairs"] == 1 and len(stats["review_queue"]) == 1 and len(cleaned) == 2


def test_exact_duplicates_are_not_counted_again_as_fuzzy_pairs():
    listing = pd.DataFrame([
        {"first_name": "Asha", "last_name": "Verma", "email": "asha@northwind-demo.example", "title": None},
        {"first_name": "Asha", "last_name": "Verma", "email": "ASHA@northwind-demo.example", "title": "CFO"},
        {"first_name": "A.", "last_name": "Verma", "email": "asha@northwind-demo.example", "title": None},
        {"first_name": "Ravi", "last_name": "Nair", "email": "ravi@northwind-demo.example", "title": "CTO"},
    ])
    cleaned, stats = deduplicate(listing, {})
    assert stats["exact_duplicate_clusters"] == 1 and stats["fuzzy_duplicate_pairs"] == 0
    assert len(cleaned) == 2 and stats["records_merged"] == 2
    merged = cleaned[cleaned["last_name"] == "Verma"].iloc[0]
    assert merged["title"] == "CFO" and merged["merged_records"] == 3


def test_merges_through_a_chain_end_in_one_record():
    # A~B and B~C merge on their own; A~C alone would only be a review pair
    listing = pd.DataFrame([
        {"first_name": "Asha", "last_name": last_name, "email": None, "company": "Northwind Demo",
         "domain_canonical": "northwind-demo.example"}
        for last_name in ("Vermaan", "Vermaa", "Verma")
    ])
    scores = [fuzz.token_sort_ratio(a, b) for a, b in (("asha vermaan", "asha vermaa"),
                                                        ("asha vermaa", "asha verma"),
                                                        ("asha vermaan", "asha verma"))]
    assert scores[0] >= 92 and scores[1] >= 92 and 75 <= scores[2] < 92
    cleaned, stats = deduplicate(listing, {})
    assert len(cleaned) == 1 and cleaned["merged_records"].iloc[0] == 3
    assert stats["fuzzy_auto_merged"] == 2 and stats["fuzzy_duplicate_pairs"] == 3
    # the third pair was unclear on its own, but there is nothing left to ask once all three are one
    assert stats["review_queue"] == [] and stats["review_pairs_not_listed"] == 0


# ---- the same limit through the web app -----------------------------------------------

def test_web_app_says_when_the_review_queue_is_cut(client):
    buffer = io.StringIO()
    crowded_list(80).drop(columns=["domain_canonical"]).to_csv(buffer, index=False)
    uploaded = client.post("/api/upload", files={"file": ("crowded.csv", buffer.getvalue().encode(), "text/csv")})
    assert uploaded.status_code == 200, uploaded.text
    session = uploaded.json()["session_id"]

    result = client.post(f"/api/{session}/deduplicate").json()
    assert result["status"] == "ok" and result["records_after"] == 80
    assert result["stats"]["fuzzy_sent_to_review"] == 2000
    assert result["stats"]["review_pairs_not_listed"] == 1160
    assert result["review_queue_stats"]["pending_count"] == 2000
    assert any("1,160 more were found and are not listed" in note for note in result["notes"])
