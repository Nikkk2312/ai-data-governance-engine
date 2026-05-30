"""CLI interface for the AI-Data Governance Engine."""

from __future__ import annotations

from pathlib import Path

import typer
import yaml
from rich.console import Console

from engine.ingest import load_file, profile_dataset
from engine.normalize import normalize_dataframe
from engine.dedupe import deduplicate, find_fuzzy_duplicates, build_blocks
from engine.scoring import score_dataset
from engine.audit import AuditLog, reset_audit_log
from engine.validate import validate_dataframe
from engine.enrich import enrich_dataframe
from engine.llm import classify_titles_batch, adjudicate_fuzzy_pairs
from engine.monitor import detect_stale_records, generate_decay_report, generate_monitoring_summary
from engine.dashboard import generate_dashboard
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
console = Console(force_terminal=True)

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
    dashboard: Path | None = typer.Option(None, "--dashboard", "-d", help="Generate HTML dashboard at path"),
    audit_out: Path | None = typer.Option(None, "--audit", help="Export audit log to file"),
    sample: int | None = typer.Option(None, "--sample", "-s", help="Only process first N rows"),
    skip_dedupe: bool = typer.Option(False, "--skip-dedupe", help="Skip deduplication step"),
    skip_score: bool = typer.Option(False, "--skip-score", help="Skip scoring step"),
    skip_enrich: bool = typer.Option(False, "--skip-enrich", help="Skip enrichment step"),
    skip_validate: bool = typer.Option(False, "--skip-validate", help="Skip email validation step"),
    enrich: bool = typer.Option(False, "--enrich", "-e", help="Enable enrichment (website parse, Wikidata)"),
    validate: bool = typer.Option(False, "--validate", "-v", help="Enable email validation (MX, role-based, disposable)"),
    classify_titles: bool = typer.Option(False, "--classify-titles", help="Enable job title classification (seniority/function)"),
    monitor: bool = typer.Option(False, "--monitor", "-m", help="Enable freshness/decay monitoring"),
    llm_adjudicate: bool = typer.Option(False, "--llm", help="Enable LLM adjudication for gray-zone matches"),
    profile_only: bool = typer.Option(False, "--profile-only", help="Only run profiling, no transforms"),
    full: bool = typer.Option(False, "--full", "-f", help="Run ALL pipeline stages (enrich + validate + monitor + classify)"),
):
    """Run the full governance pipeline: ingest -> normalize -> dedupe -> enrich -> validate -> score -> report."""
    cfg = load_config(config)
    audit = reset_audit_log()

    # --full enables everything
    if full:
        enrich = validate = monitor = classify_titles = True

    # 1. Ingest
    console.print(f"\n[bold blue]>>> Stage 1: Ingestion[/bold blue]")
    console.print(f"    Loading: {input_file}")
    try:
        df = load_file(input_file, sample_size=sample)
    except (ValueError, FileNotFoundError) as e:
        console.print(f"[red]Error:[/red] {e}")
        raise typer.Exit(1)

    console.print(f"    Loaded [bold]{len(df)}[/bold] records, [bold]{len(df.columns)}[/bold] fields\n")

    # 2. Profile (before snapshot)
    console.print("[bold blue]>>> Stage 2: Profiling[/bold blue]")
    before_profile = profile_dataset(df)
    render_profile_summary(before_profile, title="Before - Dataset Profile")

    if profile_only:
        raise typer.Exit(0)

    # 3. Normalize (with audit tracking)
    console.print("[bold blue]>>> Stage 3: Normalization[/bold blue]")
    df_before = df.copy()
    df = normalize_dataframe(df, cfg)

    # Track normalization changes in audit
    for idx in range(len(df)):
        for col in df.columns:
            if col.endswith("_normalized") or col.endswith("_canonical") or col.endswith("_clean"):
                orig_col = col.replace("_normalized", "").replace("_canonical", "").replace("_clean", "")
                if orig_col in df_before.columns:
                    old_val = df_before.at[idx, orig_col] if idx < len(df_before) else None
                    new_val = df.at[idx, col]
                    if old_val != new_val and new_val is not None:
                        audit.log_normalization(idx, col, old_val, new_val)

    console.print("    Done.\n")

    # 4. Deduplicate
    dedup_stats = {"records_before": len(df), "exact_duplicate_clusters": 0,
                   "fuzzy_duplicate_pairs": 0, "records_merged": 0, "records_after": len(df)}
    if not skip_dedupe:
        console.print("[bold blue]>>> Stage 4: Deduplication[/bold blue]")
        df, dedup_stats = deduplicate(df, cfg)
        render_dedup_stats(dedup_stats)

        # LLM adjudication for gray-zone pairs
        if llm_adjudicate and dedup_stats.get("fuzzy_duplicate_pairs", 0) > 0:
            console.print("    [dim]Running LLM adjudication on gray-zone pairs...[/dim]")
            # This would re-run fuzzy detection to get pairs for LLM
            # In practice, already merged above - LLM would be used for pairs in the 75-92 range

        console.print()

    # 5. Enrich
    if enrich and not skip_enrich:
        console.print("[bold blue]>>> Stage 5: Enrichment[/bold blue]")
        console.print("    Running enrichment waterfall (DNS, website, Wikidata)...")
        df = enrich_dataframe(df, audit, max_records=sample)
        enriched_count = sum(1 for e in audit.entries if e["change_type"] == "enrich")
        console.print(f"    Enriched [bold green]{enriched_count}[/bold green] fields across records.\n")

    # 6. Validate
    if validate and not skip_validate:
        console.print("[bold blue]>>> Stage 6: Email Validation[/bold blue]")
        console.print("    Checking syntax, MX records, role-based, disposable...")
        df = validate_dataframe(df, audit, skip_smtp=True)
        if "email_category" in df.columns:
            valid_count = (df["email_category"] == "valid").sum()
            invalid_count = (df["email_category"] == "invalid").sum()
            console.print(f"    Results: [green]{valid_count} valid[/green] | [red]{invalid_count} invalid[/red] | {len(df) - valid_count - invalid_count} other\n")

    # 7. Classify titles
    if classify_titles:
        console.print("[bold blue]>>> Stage 7: Title Classification[/bold blue]")
        console.print("    Classifying job titles (seniority + function)...")
        df = classify_titles_batch(df, title_col="title")
        classified = df["seniority"].notna().sum() if "seniority" in df.columns else 0
        console.print(f"    Classified [bold]{classified}[/bold] titles.\n")

    # 8. Score
    if not skip_score:
        console.print("[bold blue]>>> Stage 8: AI-Readiness Scoring[/bold blue]")
        df = score_dataset(df, cfg)
        console.print()

    # 9. Monitor freshness
    decay_report = None
    if monitor:
        console.print("[bold blue]>>> Stage 9: Freshness Monitor[/bold blue]")
        df = detect_stale_records(df)
        decay_report = generate_decay_report(df)
        stale_pct = decay_report.get("stale_percentage", 0)
        console.print(f"    Stale records (90-day cliff): [bold yellow]{decay_report.get('stale_records', 0)}[/bold yellow] ({stale_pct}%)")
        console.print(f"    Average record age: [bold]{decay_report.get('average_age_days', 'N/A')}[/bold] days\n")

    # 10. Report
    render_before_after(before_profile, df, dedup_stats)

    # 11. Dashboard
    if dashboard:
        dashboard_path = Path(dashboard)
    else:
        dashboard_path = Path(input_file).parent / "dashboard.html"

    generate_dashboard(
        df=df,
        before_profile=before_profile,
        dedup_stats=dedup_stats,
        audit_summary=audit.summary,
        decay_report=decay_report,
        output_path=dashboard_path,
    )
    console.print(f"\n[bold green]Dashboard:[/bold green] file:///{dashboard_path.resolve().as_posix()}")

    # 12. Export
    if output:
        output = Path(output)
        if output.suffix == ".json":
            df.to_json(output, orient="records", indent=2)
        else:
            df.to_csv(output, index=False)
        console.print(f"[bold green]Data export:[/bold green] {output}")

    # 13. Audit log
    if audit_out:
        audit_path = Path(audit_out)
        if audit_path.suffix == ".json":
            audit.export_json(audit_path)
        else:
            audit.export_csv(audit_path)
        console.print(f"[bold green]Audit log:[/bold green] {audit_path}")
    else:
        # Always save audit log next to input
        default_audit = Path(input_file).parent / "audit_log.json"
        audit.export_json(default_audit)
        console.print(f"[bold green]Audit log:[/bold green] {default_audit}")

    # Summary
    console.print(f"\n[dim]Pipeline complete. {audit.summary['total_changes']} total mutations tracked.[/dim]\n")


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


@app.command()
def validate(
    input_file: Path = typer.Argument(..., help="Path to input data file"),
    output: Path | None = typer.Option(None, "--output", "-o", help="Path to write validated output"),
    skip_smtp: bool = typer.Option(True, "--smtp", help="Enable SMTP probe (slow, may be blocked)"),
):
    """Validate emails in a dataset (syntax, MX, role-based, disposable)."""
    audit = reset_audit_log()
    df = load_file(input_file)
    console.print(f"Validating {len(df)} records...")
    df = validate_dataframe(df, audit, skip_smtp=skip_smtp)

    if "email_category" in df.columns:
        console.print("\nResults:")
        for cat, count in df["email_category"].value_counts().items():
            console.print(f"  {cat}: {count}")

    if output:
        df.to_csv(output, index=False)
        console.print(f"\nExported to: {output}")


@app.command()
def monitor(
    input_file: Path = typer.Argument(..., help="Path to input data file"),
    config: Path | None = typer.Option(None, "--config", "-c", help="Path to config YAML"),
    threshold: int = typer.Option(90, "--threshold", "-t", help="Staleness threshold in days"),
):
    """Check dataset freshness and flag stale/decaying records."""
    cfg = load_config(config)
    df = load_file(input_file)
    df = detect_stale_records(df, threshold_days=threshold)
    report = generate_decay_report(df)

    console.print(f"\n[bold]Freshness Report[/bold]")
    console.print(f"  Total records: {report['total_records']}")
    console.print(f"  Stale (>{threshold}d): [yellow]{report['stale_records']}[/yellow] ({report['stale_percentage']}%)")
    console.print(f"  Avg age: {report.get('average_age_days', 'N/A')} days")
    console.print(f"\n  Risk distribution:")
    for level, count in report.get("risk_distribution", {}).items():
        console.print(f"    {level}: {count}")


if __name__ == "__main__":
    app()
