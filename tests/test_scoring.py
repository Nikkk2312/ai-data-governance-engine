"""Tests for scoring module."""

import pandas as pd
from engine.scoring import score_completeness, score_consistency, score_record, assign_tier


def make_complete_row():
    return pd.Series({
        "email": "john@acme.com",
        "first_name": "John",
        "last_name": "Smith",
        "company": "Acme Corp",
        "domain": "acme.com",
        "phone": "+1-555-0101",
        "title": "VP Sales",
    })


def make_sparse_row():
    return pd.Series({
        "email": "john@acme.com",
        "first_name": None,
        "last_name": None,
        "company": None,
        "domain": None,
    })


class TestCompleteness:
    def test_full_record(self):
        row = make_complete_row()
        score = score_completeness(row, ["email", "first_name", "last_name", "company", "domain"], ["phone", "title"])
        assert score >= 0.9

    def test_sparse_record(self):
        row = make_sparse_row()
        score = score_completeness(row, ["email", "first_name", "last_name", "company", "domain"], [])
        assert score == 0.2  # 1 out of 5 required fields


class TestConsistency:
    def test_valid_email(self):
        row = pd.Series({"email": "valid@domain.com"})
        score = score_consistency(row, ["email_format"])
        assert score == 1.0

    def test_invalid_email(self):
        row = pd.Series({"email": "not-an-email"})
        score = score_consistency(row, ["email_format"])
        assert score == 0.0


class TestTierAssignment:
    def test_ai_ready(self):
        tiers = {"ai_ready": {"min_score": 0.80, "label": "AI-Ready"},
                 "needs_work": {"min_score": 0.50, "label": "Needs Work"},
                 "not_ready": {"min_score": 0.0, "label": "Not AI-Ready"}}
        assert assign_tier(0.85, tiers) == "AI-Ready"
        assert assign_tier(0.65, tiers) == "Needs Work"
        assert assign_tier(0.30, tiers) == "Not AI-Ready"
