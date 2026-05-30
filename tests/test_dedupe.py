"""Tests for deduplication module."""

import pandas as pd
from engine.dedupe import build_blocks, find_exact_duplicates, find_fuzzy_duplicates


def make_test_df():
    return pd.DataFrame([
        {"email_normalized": "john@acme.com", "company_name_clean": "Acme Corp", "domain_canonical": "acme.com"},
        {"email_normalized": "john@acme.com", "company_name_clean": "Acme Corporation", "domain_canonical": "acme.com"},
        {"email_normalized": "jane@globex.io", "company_name_clean": "Globex", "domain_canonical": "globex.io"},
        {"email_normalized": "bob@initech.com", "company_name_clean": "Initech", "domain_canonical": "initech.com"},
    ])


class TestBlocking:
    def test_builds_blocks_from_keys(self):
        df = make_test_df()
        blocks = build_blocks(df, ["domain_canonical"])
        # acme.com should have 2 records
        assert any(len(v) == 2 for v in blocks.values())

    def test_single_records_excluded(self):
        df = make_test_df()
        blocks = build_blocks(df, ["email_normalized"])
        # Only john@acme.com appears twice
        for indices in blocks.values():
            assert len(indices) >= 2


class TestExactDuplicates:
    def test_finds_exact_email_match(self):
        df = make_test_df()
        clusters = find_exact_duplicates(df, ["email_normalized"])
        assert len(clusters) == 1
        assert len(list(clusters[0])) == 2


class TestFuzzyDuplicates:
    def test_finds_fuzzy_company_match(self):
        df = make_test_df()
        blocks = build_blocks(df, ["domain_canonical"])
        pairs = find_fuzzy_duplicates(df, blocks, ["company_name_clean"], threshold=70)
        # "Acme Corp" vs "Acme Corporation" should match
        assert len(pairs) >= 1
        assert pairs[0]["similarity"] > 70
