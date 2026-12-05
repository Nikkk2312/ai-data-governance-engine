"""CSV clean-up in one call: read a CSV, run the local steps, return a CSV.

Two steps run here and both are local, with no outside lookup:
- "normalize": the normalization stage (clean copies of email, website,
  company and title, name casing, country spelling)
- "country": fill a missing country from the email's country-code ending

The step names "validate", "enrich" and "phone" are accepted but nothing
is run for them in this module. They are reported under ``steps_skipped``,
never under ``steps_executed``.

Every cell is read as text, so codes such as "02139" keep their leading
zeros and whole numbers do not turn into "5.0".
"""

from __future__ import annotations

import io
import uuid
from datetime import datetime

import pandas as pd

from engine.normalize import normalize_dataframe
from engine.tld_country import populate_country_from_email

# Steps this module really runs, in the order they run.
AVAILABLE_STEPS = ("normalize", "country")
DEFAULT_STEPS = list(AVAILABLE_STEPS)

SKIPPED_NOTE = "These steps are not run by this module. Use their own stages for them."


def _split_steps(steps) -> tuple[list[str], list[str]]:
    """Requested steps as (steps to run, steps asked for but not run here)."""
    if steps is None:
        steps = DEFAULT_STEPS
    elif isinstance(steps, str):
        steps = [steps]
    wanted = [str(step).strip().lower() for step in steps]
    to_run = [step for step in AVAILABLE_STEPS if step in wanted]
    skipped = [step for step in dict.fromkeys(wanted) if step not in AVAILABLE_STEPS]
    return to_run, skipped


class CSVEnrichmentPipeline:
    """Runs the local clean-up steps on a CSV or DataFrame in one call."""

    def __init__(self):
        self.jobs: dict[str, dict] = {}
        self.total_processed = 0

    def enrich_csv(self, csv_content: str, steps: list[str] = None,
                   job_id: str = None) -> tuple[str, dict]:
        """
        Take raw CSV content, run the requested local steps, return the CSV.

        Steps that run: normalize, country. Other names (validate, enrich,
        phone) are listed under "steps_skipped" in the stats. Cells are read
        as text and blank cells stay blank.
        """
        to_run, skipped = _split_steps(steps)

        job_id = job_id or f"csv_job_{uuid.uuid4().hex[:12]}"

        try:
            # Text only: no number or date guessing, and only an empty cell is missing.
            df = pd.read_csv(io.StringIO(csv_content), dtype=str, keep_default_na=False, na_values=[""])
        except Exception as e:
            return "", {"error": f"Failed to parse CSV: {str(e)}"}

        original_records = len(df)
        original_cols = len(df.columns)
        changes_log = []

        # Run pipeline steps
        if "normalize" in to_run:
            df = normalize_dataframe(df, {})
            changes_log.append("normalize")

        if "country" in to_run:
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
            "steps_skipped": skipped,
            "completed_at": datetime.now().isoformat(),
        }
        if skipped:
            stats["note"] = SKIPPED_NOTE

        self.jobs[job_id] = stats
        self.total_processed += original_records

        return output, stats

    def enrich_dataframe(self, df: pd.DataFrame, steps: list[str] = None) -> tuple[pd.DataFrame, dict]:
        """Run the requested local steps on a DataFrame.

        "steps_executed" lists only the steps that ran (normalize, country).
        """
        to_run, skipped = _split_steps(steps)

        original_cols = len(df.columns)
        df = df.copy()

        if "normalize" in to_run:
            df = normalize_dataframe(df, {})
        if "country" in to_run:
            df, _ = populate_country_from_email(df)

        stats = {
            "records_processed": len(df),
            "columns_added": len(df.columns) - original_cols,
            "steps_executed": to_run,
            "steps_skipped": skipped,
        }
        if skipped:
            stats["note"] = SKIPPED_NOTE
        return df, stats

    def get_job(self, job_id: str) -> dict:
        return self.jobs.get(job_id, {"error": "Job not found"})

    def get_stats(self) -> dict:
        return {
            "total_jobs": len(self.jobs),
            "total_records_processed": self.total_processed,
        }
