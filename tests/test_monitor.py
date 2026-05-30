"""Tests for freshness monitoring module."""

import pandas as pd
from engine.monitor import detect_stale_records, generate_decay_report


class TestDecayDetection:
    def test_fresh_record(self):
        df = pd.DataFrame([{"last_modified": "2026-05-28"}])
        result = detect_stale_records(df, threshold_days=90)
        assert result.at[0, "is_stale"] == False
        assert result.at[0, "decay_risk"] == "low"

    def test_stale_record(self):
        df = pd.DataFrame([{"last_modified": "2024-01-01"}])
        result = detect_stale_records(df, threshold_days=90)
        assert result.at[0, "is_stale"] == True
        assert result.at[0, "decay_risk"] in ("high", "critical")

    def test_missing_date(self):
        df = pd.DataFrame([{"last_modified": None}])
        result = detect_stale_records(df, threshold_days=90)
        assert result.at[0, "is_stale"] == True
        assert result.at[0, "decay_risk"] == "high"


class TestDecayReport:
    def test_report_structure(self):
        df = pd.DataFrame([
            {"last_modified": "2026-05-28"},
            {"last_modified": "2024-01-01"},
            {"last_modified": "2025-01-01"},
        ])
        df = detect_stale_records(df, threshold_days=90)
        report = generate_decay_report(df)

        assert "total_records" in report
        assert "stale_records" in report
        assert "risk_distribution" in report
        assert report["total_records"] == 3
