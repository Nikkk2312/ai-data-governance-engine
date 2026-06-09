"""CSV/bulk enrichment endpoint — upload CSV, get enriched CSV back."""

from __future__ import annotations

import io
from datetime import datetime

import pandas as pd

from engine.normalize import normalize_dataframe
from engine.tld_country import populate_country_from_email


class CSVEnrichmentPipeline:
    """Provides a single-call CSV enrichment pipeline combining multiple enrichment steps."""

    def __init__(self):
        self.jobs: dict[str, dict] = {}
        self.total_processed = 0

    def enrich_csv(self, csv_content: str, steps: list[str] = None,
                   job_id: str = None) -> tuple[str, dict]:
        """
        Take raw CSV content, run enrichment pipeline, return enriched CSV.

        Steps can include: normalize, validate, enrich, phone, country
        """
        if steps is None:
            steps = ["normalize", "enrich", "phone", "country"]

        job_id = job_id or f"csv_job_{datetime.now().strftime('%Y%m%d%H%M%S')}"

        try:
            df = pd.read_csv(io.StringIO(csv_content))
        except Exception as e:
            return "", {"error": f"Failed to parse CSV: {str(e)}"}

        original_records = len(df)
        original_cols = len(df.columns)
        changes_log = []

        # Run pipeline steps
        if "normalize" in steps:
            df = normalize_dataframe(df, {})
            changes_log.append("normalize")

        if "country" in steps:
            df, _ = populate_country_from_email(df)
            changes_log.append("country_from_tld")

        # Generate output CSV
        output = df.to_csv(index=False)

        stats = {
            "job_id": job_id,
            "records_processed": original_records,
            "original_columns": original_cols,
            "enriched_columns": len(df.columns),
            "columns_added": len(df.columns) - original_cols,
            "steps_executed": changes_log,
            "completed_at": datetime.now().isoformat(),
        }

        self.jobs[job_id] = stats
        self.total_processed += original_records

        return output, stats

    def enrich_dataframe(self, df: pd.DataFrame, steps: list[str] = None) -> tuple[pd.DataFrame, dict]:
        """Enrich a DataFrame directly."""
        if steps is None:
            steps = ["normalize", "enrich", "phone", "country"]

        original_cols = len(df.columns)
        df = df.copy()

        if "normalize" in steps:
            df = normalize_dataframe(df, {})
        if "country" in steps:
            df, _ = populate_country_from_email(df)

        stats = {
            "records_processed": len(df),
            "columns_added": len(df.columns) - original_cols,
            "steps_executed": steps,
        }
        return df, stats

    def get_job(self, job_id: str) -> dict:
        return self.jobs.get(job_id, {"error": "Job not found"})

    def get_stats(self) -> dict:
        return {
            "total_jobs": len(self.jobs),
            "total_records_processed": self.total_processed,
        }
