"""Tests for freshness monitoring module."""

from datetime import date, timedelta

import pandas as pd
from engine.monitor import detect_stale_records, generate_decay_report


def days_ago(days: int) -> str:
    """A date relative to today, so these tests do not go stale themselves."""
    return (date.today() - timedelta(days=days)).isoformat()


class TestDecayDetection:
    def test_fresh_record(self):
        df = pd.DataFrame([{"last_modified": days_ago(7)}])
        result = detect_stale_records(df, threshold_days=90)
        assert result.at[0, "is_stale"] == False
        assert result.at[0, "decay_risk"] == "low"

    def test_stale_record(self):
        df = pd.DataFrame([{"last_modified": days_ago(400)}])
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
            {"last_modified": days_ago(7)},
            {"last_modified": days_ago(700)},
            {"last_modified": days_ago(300)},
        ])
        df = detect_stale_records(df, threshold_days=90)
        report = generate_decay_report(df)

        assert "total_records" in report
        assert "stale_records" in report
        assert "risk_distribution" in report
        assert report["total_records"] == 3
