"""Tests for normalization module."""

import pytest
from engine.normalize import (
    normalize_email,
    canonicalize_domain,
    clean_company_name,
    proper_case_name,
)


class TestNormalizeEmail:
    def test_basic(self):
        assert normalize_email("John.Smith@ACME.com") == "john.smith@acme.com"

    def test_plus_tag_removal(self):
        assert normalize_email("user+newsletter@domain.com") == "user@domain.com"

    def test_whitespace(self):
        assert normalize_email("  alice@test.io  ") == "alice@test.io"

    def test_none(self):
        assert normalize_email(None) is None

    def test_empty(self):
        assert normalize_email("") is None


class TestCanonicalizeDomain:
    def test_strip_protocol_and_www(self):
        assert canonicalize_domain("https://www.acmecorp.com") == "acmecorp.com"

    def test_strip_path_and_params(self):
        assert canonicalize_domain("http://globex.io/about?utm=google") == "globex.io"

    def test_bare_domain(self):
        assert canonicalize_domain("techstart.co") == "techstart.co"

    def test_www_only(self):
        assert canonicalize_domain("www.example.com") == "example.com"

    def test_none(self):
        assert canonicalize_domain(None) is None


class TestCleanCompanyName:
    def test_strip_inc(self):
        assert clean_company_name("Acme Corp Inc.") == "Acme Corp"

    def test_strip_llc(self):
        assert clean_company_name("Globex LLC") == "Globex"

    def test_strip_comma_inc(self):
        assert clean_company_name("Acme Corp, Inc.") == "Acme Corp"

    def test_strip_limited(self):
        assert clean_company_name("BigCorp Limited") == "BigCorp"

    def test_strip_gmbh(self):
        assert clean_company_name("Enterprise Solutions GmbH") == "Enterprise Solutions"

    def test_no_suffix(self):
        assert clean_company_name("TechStart") == "TechStart"

    def test_none(self):
        assert clean_company_name(None) is None


class TestProperCaseName:
    def test_all_caps(self):
        assert proper_case_name("JOHN") == "John"

    def test_all_lower(self):
        assert proper_case_name("smith") == "Smith"

    def test_already_proper(self):
        assert proper_case_name("Alice") == "Alice"

    def test_none(self):
        assert proper_case_name(None) is None
