"""Tests for email validation module."""

from engine.validate import (
    validate_email_syntax,
    detect_role_based,
    detect_disposable,
    categorize_email,
)


class TestEmailSyntax:
    def test_valid(self):
        result = validate_email_syntax("john@acme.com")
        assert result["valid_syntax"] is True
        assert result["domain"] == "acme.com"

    def test_invalid_no_at(self):
        result = validate_email_syntax("not-an-email")
        assert result["valid_syntax"] is False

    def test_invalid_spaces(self):
        result = validate_email_syntax("has spaces@domain.com")
        assert result["valid_syntax"] is False

    def test_none(self):
        result = validate_email_syntax(None)
        assert result["valid_syntax"] is False


class TestRoleBased:
    def test_info(self):
        assert detect_role_based("info@company.com") is True

    def test_sales(self):
        assert detect_role_based("sales@company.com") is True

    def test_support(self):
        assert detect_role_based("support@company.com") is True

    def test_personal(self):
        assert detect_role_based("john.smith@company.com") is False

    def test_noreply(self):
        assert detect_role_based("noreply@company.com") is True


class TestDisposable:
    def test_mailinator(self):
        assert detect_disposable("test@mailinator.com") is True

    def test_yopmail(self):
        assert detect_disposable("test@yopmail.com") is True

    def test_normal_domain(self):
        assert detect_disposable("test@gmail.com") is False

    def test_company_domain(self):
        assert detect_disposable("john@acme.com") is False


class TestCategorize:
    def test_invalid_syntax(self):
        cat, score = categorize_email({"valid_syntax": False})
        assert cat == "invalid"
        assert score == 0.0

    def test_disposable(self):
        cat, score = categorize_email({"valid_syntax": True, "is_disposable": True, "has_mx": True})
        assert cat == "disposable"
        assert score < 0.3

    def test_role_based(self):
        cat, score = categorize_email({"valid_syntax": True, "is_disposable": False, "is_role_based": True, "has_mx": True})
        assert cat == "role-based"

    def test_no_mx(self):
        cat, score = categorize_email({"valid_syntax": True, "is_disposable": False, "is_role_based": False, "has_mx": False})
        assert cat == "invalid"

    def test_valid_smtp(self):
        cat, score = categorize_email({"valid_syntax": True, "is_disposable": False, "is_role_based": False, "has_mx": True, "smtp_valid": True, "is_catch_all": False})
        assert cat == "valid"
        assert score >= 0.9
