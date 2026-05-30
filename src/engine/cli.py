"""CLI interface for the AI-Data Governance Engine."""

from __future__ import annotations

from pathlib import Path

import typer
import yaml
from rich.console import Console

from engine.ingest import load_file, profile_dataset
from engine.normalize import normalize_dataframe
from engine.dedupe import deduplicate
from engine.scoring import score_dataset
from engine.report import (
    render_profile_summary,
    render_dedup_stats,
    render_scoring_summary,
    render_before_after,
)

app = typer.Typer(
    name="forge",
    help="AI-Ready Data & Enrichment Governance Engine — clean, dedupe, score, and govern your GTM data.",
    no_args_is_help=True,
)
console = Console()

DEFAULT_CONFIG = Path(__file__).parent.parent.parent / "config" / "default.yaml"


def load_config(config_path: Path | None = None) -> dict:
    """Load YAML configuration."""
    path = config_path or DEFAULT_CONFIG
    if path.exists():
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    return {}


@app.command()
def run(
    input_file: Path = typer.Argument(..., help="Path to input data file (CSV, JSON, XLSX)"),
    config: Path | None = typer.Option(None, "--config", "-c", help="Path to config YAML"),
    output: Path | None = typer.Option(None, "--output", "-o", help="Path to write cleaned output"),
    sample: int | None = typer.Option(None, "--sample", "-s", help="Only process first N rows"),
    skip_dedupe: bool = typer.Option(False, "--skip-dedupe", help="Skip deduplication step"),
    skip_score: bool = typer.Option(False, "--skip-score", help="Skip scoring step"),
    profile_only: bool = typer.Option(False, "--profile-only", help="Only run profiling, no transforms"),
):
    """Run the full governance pipeline: ingest -> normalize -> dedupe -> score -> report."""
    cfg = load_config(config)

    # 1. Ingest
    console.print(f"\n[bold blue]Loading:[/bold blue] {input_file}")
    try:
        df = load_file(input_file, sample_size=sample)
    except (ValueError, FileNotFoundError) as e:
        console.print(f"[red]Error:[/red] {e}")
        raise typer.Exit(1)

    console.print(f"  Loaded [bold]{len(df)}[/bold] records, [bold]{len(df.columns)}[/bold] fields\n")

    # 2. Profile (before snapshot)
    before_profile = profile_dataset(df)
    render_profile_summary(before_profile, title="Before — Dataset Profile")

    if profile_only:
        raise typer.Exit(0)

    # 3. Normalize
    console.print("[bold blue]Normalizing...[/bold blue]")
    df = normalize_dataframe(df, cfg)
    console.print("  Done.\n")

    # 4. Deduplicate
    dedup_stats = {"records_before": len(df), "exact_duplicate_clusters": 0,
                   "fuzzy_duplicate_pairs": 0, "records_merged": 0, "records_after": len(df)}
    if not skip_dedupe:
        console.print("[bold blue]Deduplicating...[/bold blue]")
        df, dedup_stats = deduplicate(df, cfg)
        render_dedup_stats(dedup_stats)
        console.print()

    # 5. Score
    if not skip_score:
        console.print("[bold blue]Scoring AI-readiness...[/bold blue]")
        df = score_dataset(df, cfg)
        console.print()

    # 6. Report
    render_before_after(before_profile, df, dedup_stats)

    # 7. Export
    if output:
        output = Path(output)
        if output.suffix == ".json":
            df.to_json(output, orient="records", indent=2)
        else:
            df.to_csv(output, index=False)
        console.print(f"\n[green]Cleaned data exported to:[/green] {output}\n")


@app.command()
def profile(
    input_file: Path = typer.Argument(..., help="Path to input data file"),
    sample: int | None = typer.Option(None, "--sample", "-s", help="Only profile first N rows"),
):
    """Profile a dataset without transforming it."""
    df = load_file(input_file, sample_size=sample)
    prof = profile_dataset(df)
    render_profile_summary(prof)


@app.command()
def score(
    input_file: Path = typer.Argument(..., help="Path to input data file"),
    config: Path | None = typer.Option(None, "--config", "-c", help="Path to config YAML"),
):
    """Score an already-cleaned dataset for AI-readiness."""
    cfg = load_config(config)
    df = load_file(input_file)
    df = score_dataset(df, cfg)
    render_scoring_summary(df)


if __name__ == "__main__":
    app()
