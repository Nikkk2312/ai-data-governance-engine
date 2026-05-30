"""Tests for audit log module."""

from engine.audit import AuditLog


class TestAuditLog:
    def test_basic_logging(self):
        log = AuditLog()
        log.log(0, "email", "OLD@test.com", "old@test.com", "normalize")
        assert len(log.entries) == 1
        assert log.entries[0]["field"] == "email"
        assert log.entries[0]["old_value"] == "OLD@test.com"
        assert log.entries[0]["new_value"] == "old@test.com"

    def test_skips_no_change(self):
        log = AuditLog()
        log.log(0, "email", "same@test.com", "same@test.com", "normalize")
        assert len(log.entries) == 0

    def test_summary(self):
        log = AuditLog()
        log.log_normalization(0, "email", "A@test.com", "a@test.com")
        log.log_normalization(1, "email", "B@test.com", "b@test.com")
        log.log_enrichment(0, "industry", None, "SaaS", "wikidata", 0.9)

        summary = log.summary
        assert summary["total_changes"] == 3
        assert summary["by_type"]["normalize"] == 2
        assert summary["by_type"]["enrich"] == 1
        assert summary["unique_records_affected"] == 2

    def test_export_dataframe(self):
        log = AuditLog()
        log.log_normalization(0, "email", "A@test.com", "a@test.com")
        df = log.to_dataframe()
        assert len(df) == 1
        assert "timestamp" in df.columns
        assert "field" in df.columns
