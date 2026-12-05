"""CLI interface for the AI-Data Governance Engine."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import typer
from rich.console import Console

from engine import columns as cols
from engine.audit import reset_audit_log
from engine.config import ConfigError, load_config
from engine.dashboard import generate_dashboard
from engine.dedupe import deduplicate
from engine.dedupe import limit_notes as dedupe_limit_notes
from engine.enrich import enrich_dataframe
from engine.ingest import load_file, profile_dataset
from engine.llm import adjudicate_match, classify_titles_batch, llm_status
from engine.monitor import detect_stale_records, generate_decay_report
from engine.normalize import normalize_dataframe
from engine.phone import normalize_phones_in_dataframe
from engine.report import (
    render_before_after,
    render_dedup_stats,
    render_profile_summary,
    render_scoring_summary,
)
from engine.sample import DATE_COLUMN, is_bundled_sample, rebase_dates
from engine.scoring import score_dataset
from engine.validate import validate_dataframe

app = typer.Typer(
    name="forge",
    help="AI-Ready Data & Enrichment Governance Engine: clean, dedupe, score, and govern your GTM data.",
    no_args_is_help=True,
)
console = Console()

DEFAULT_OUTPUT_DIR = "forge_output"


def _use_utf8_output() -> None:
    """Make sure progress bars and box characters never crash a non-UTF-8 console (Windows)."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def _fail(message: str) -> None:
    console.print(f"[red]Error:[/red] {message}")
    raise typer.Exit(1)


def _load_config_or_exit(config_path: Path | None) -> dict:
    try:
        return load_config(config_path)
    except ConfigError as exc:
        _fail(str(exc))


def _load_or_exit(input_file: Path, sample: int | None = None):
    """Load a data file or stop with a plain message (no traceback)."""
    try:
        df = load_file(input_file, sample_size=sample)
    except ValueError as exc:  # DataLoadError is a ValueError
        _fail(str(exc))
    except OSError as exc:
        _fail(f"Could not read {input_file}: {exc}")
    renamed = df.attrs.get("renamed_columns") or {}
    if renamed:
        pairs = ", ".join(f"'{old}' to {new}" for old, new in renamed.items())
        console.print(f"    [dim]Column names standardised: {pairs}[/dim]")
    if is_bundled_sample(input_file):
        df = rebase_dates(df, DATE_COLUMN)
        console.print("    [dim]Bundled sample: its dates are shifted so the newest record is from yesterday.[/dim]")
    return df


def _write_table(df, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".json":
        df.to_json(path, orient="records", indent=2)
    else:
        df.to_csv(path, index=False)


@app.callback()
def _main() -> None:
    _use_utf8_output()


@app.command()
def run(
    input_file: Path = typer.Argument(..., help="Path to input data file (CSV, JSON, XLSX)"),
    config: Path | None = typer.Option(None, "--config", "-c", help="Path to config YAML"),
    output: Path | None = typer.Option(None, "--output", "-o", help="Path to write cleaned output"),
    dashboard: Path | None = typer.Option(None, "--dashboard", "-d", help="Generate HTML dashboard at path"),
    audit_out: Path | None = typer.Option(None, "--audit", help="Export audit log to file"),
    output_dir: Path = typer.Option(Path(DEFAULT_OUTPUT_DIR), "--output-dir",
                                    help="Folder for the cleaned list, dashboard, audit log and review queue"),
    sample: int | None = typer.Option(None, "--sample", "-s", help="Only process first N rows"),
    skip_dedupe: bool = typer.Option(False, "--skip-dedupe", help="Skip deduplication step"),
    skip_score: bool = typer.Option(False, "--skip-score", help="Skip scoring step"),
    skip_enrich: bool = typer.Option(False, "--skip-enrich", help="Skip enrichment step"),
    skip_validate: bool = typer.Option(False, "--skip-validate", help="Skip email validation step"),
    enrich: bool = typer.Option(False, "--enrich", "-e", help="Enable enrichment (website parse, Wikidata)"),
    validate: bool = typer.Option(False, "--validate", "-v", help="Enable email validation (MX, role-based, disposable)"),
    classify_titles: bool = typer.Option(False, "--classify-titles", help="Enable job title classification (seniority/function)"),
    monitor: bool = typer.Option(False, "--monitor", "-m", help="Enable freshness/decay monitoring"),
    llm_adjudicate: bool = typer.Option(False, "--llm", help="Ask the local LLM (Ollama) about gray-zone duplicate pairs"),
    profile_only: bool = typer.Option(False, "--profile-only", help="Only run profiling, no transforms"),
    full: bool = typer.Option(False, "--full", "-f", help="Run ALL pipeline stages (enrich + validate + monitor + classify)"),
):
    """Run the full governance pipeline: ingest -> normalize -> dedupe -> enrich -> validate -> score -> report."""
    cfg = _load_config_or_exit(config)
    audit = reset_audit_log()
    notes: list[str] = []  # optional steps that were off or could not run, shown at the end

    # --full enables everything
    if full:
        enrich = validate = monitor = classify_titles = True

    # 1. Ingest
    console.print("\n[bold blue]>>> Stage 1: Ingestion[/bold blue]")
    console.print(f"    Loading: {input_file}")
    df = _load_or_exit(input_file, sample)
    console.print(f"    Loaded [bold]{len(df)}[/bold] records, [bold]{len(df.columns)}[/bold] fields\n")

    # 2. Profile (before snapshot)
    console.print("[bold blue]>>> Stage 2: Profiling[/bold blue]")
    before_profile = profile_dataset(df)
    render_profile_summary(before_profile, title="Before - Dataset Profile")

    if profile_only:
        raise typer.Exit(0)

    # 3. Normalize (with audit tracking)
    console.print("[bold blue]>>> Stage 3: Normalization[/bold blue]")
    df = normalize_dataframe(df, cfg)
    changed = 0
    for col in df.columns:
        for suffix in ("_normalized", "_canonical", "_clean", "_standardized"):
            source = col[: -len(suffix)]
            if col.endswith(suffix) and source in df.columns:
                for idx in df.index:
                    old_val, new_val = cols.text(df.at[idx, source]), cols.text(df.at[idx, col])
                    if new_val and old_val != new_val:
                        audit.log_normalization(idx, col, old_val, new_val)
                        changed += 1
    region = cfg.get("normalization", {}).get("phone", {}).get("default_region", "US")
    df = normalize_phones_in_dataframe(df, audit, default_region=region)
    phone_info = df.attrs.get("phone", {})
    console.print(f"    Cleaned [bold]{changed}[/bold] values (emails, domains, company names, job titles).")
    if phone_info.get("numbers_found"):
        console.print(f"    Phones: [bold]{phone_info['valid']}[/bold] valid, "
                      f"{phone_info['invalid']} not valid, written as E.164.")
    console.print()

    # 4. Deduplicate
    dedup_stats = {"records_before": len(df), "exact_duplicate_clusters": 0,
                   "fuzzy_duplicate_pairs": 0, "records_merged": 0, "records_after": len(df), "review_queue": []}
    if not skip_dedupe:
        console.print("[bold blue]>>> Stage 4: Deduplication[/bold blue]")
        adjudicator = None
        if llm_adjudicate:
            status = llm_status()
            if status["available"]:
                adjudicator = adjudicate_match
                console.print(f"    Local LLM is on ({status['model']}): it is asked about gray-zone pairs.")
            else:
                notes.append(f"--llm was asked for but no model is reachable ({status['reason']}). "
                             "Gray-zone pairs went to the review queue instead.")
        df, dedup_stats = deduplicate(df, cfg, audit=audit, adjudicator=adjudicator)
        render_dedup_stats(dedup_stats)
        console.print(f"    Merged automatically: {dedup_stats['records_merged']} records "
                      f"({dedup_stats.get('fields_filled_from_duplicates', 0)} empty fields filled from the merged copies).")
        if dedup_stats.get("llm_merged"):
            console.print(f"    Merged on the LLM's answer: {dedup_stats['llm_merged']} pairs.")
        if dedup_stats.get("fuzzy_sent_to_review"):
            console.print(f"    [yellow]{dedup_stats['fuzzy_sent_to_review']} possible duplicate pairs were NOT merged[/yellow] "
                          "and wait for a person in the review queue file.")
        for limit_note in dedupe_limit_notes(dedup_stats):
            console.print(f"    [yellow]{limit_note}[/yellow]")
        console.print()

    # 5. Enrich
    if enrich and not skip_enrich:
        console.print("[bold blue]>>> Stage 5: Enrichment[/bold blue]")
        console.print("    Running enrichment waterfall (DNS, website, Wikidata)...")
        enrich_cfg = cfg.get("enrichment", {})
        df = enrich_dataframe(df, audit, max_records=sample, budget_seconds=enrich_cfg.get("budget_seconds", 45),
                              use_wikidata=enrich_cfg.get("wikidata", True))
        info = df.attrs.get("enrichment", {})
        console.print(f"    Looked up [bold]{info.get('domains_checked', 0)}[/bold] company domains: "
                      f"[green]{info.get('live', 0)} live[/green], {info.get('not_live', 0)} not found.")
        console.print(f"    {info.get('note', '')}\n")
        if info.get("network") != "ok" or (info.get("reserved") and not info.get("domains_checked")):
            notes.append(f"Enrichment: {info.get('note', '')}")

    # 6. Validate
    if validate and not skip_validate:
        console.print("[bold blue]>>> Stage 6: Email Validation[/bold blue]")
        console.print("    Checking syntax, MX records, role-based, disposable...")
        df = validate_dataframe(df, audit, skip_smtp=cfg.get("validation", {}).get("skip_smtp", True))
        info = df.attrs.get("validation", {})
        if "email_category" in df.columns:
            counts = df["email_category"].value_counts().to_dict()
            console.print("    Results: " + " | ".join(f"{count} {name}" for name, count in counts.items()))
            console.print(f"    {info.get('note', '')}\n")
            if info.get("dns") in ("unreachable", "partial"):
                notes.append(f"Email validation: {info.get('note', '')}")
            notes.append("Mailboxes were not probed over SMTP (off by default), so no address is marked 'valid': "
                         "'unknown' means the syntax and the mail server look fine.")
        else:
            console.print(f"    {info.get('note', 'No email column found.')}\n")

    # 7. Classify titles
    if classify_titles:
        console.print("[bold blue]>>> Stage 7: Title Classification[/bold blue]")
        console.print("    Classifying job titles (seniority + function)...")
        df = classify_titles_batch(df)
        info = df.attrs.get("classify", {})
        console.print(f"    Classified [bold]{info.get('by_rules', 0) + info.get('by_llm', 0)}[/bold] of "
                      f"{info.get('titles', 0)} titles ({info.get('by_llm', 0)} with the LLM).\n")
        if info.get("llm") == "off":
            notes.append(info.get("note", ""))

    # 8. Score
    if not skip_score:
        console.print("[bold blue]>>> Stage 8: AI-Readiness Scoring[/bold blue]")
        df = score_dataset(df, cfg)
        console.print()

    # 9. Monitor freshness
    decay_report = None
    if monitor:
        console.print("[bold blue]>>> Stage 9: Freshness Monitor[/bold blue]")
        threshold = cfg.get("scoring", {}).get("rubric", {}).get("currentness", {}).get("stale_threshold_days", 90)
        df = detect_stale_records(df, threshold_days=threshold)
        decay_report = generate_decay_report(df)
        if df.attrs.get("monitor", {}).get("date_column") is None:
            notes.append("Freshness: the list has no last-modified or created date column, so every record counts as stale.")
        stale_pct = decay_report.get("stale_percentage", 0)
        console.print(f"    Stale records ({threshold}-day cliff): [bold yellow]{decay_report.get('stale_records', 0)}[/bold yellow] ({stale_pct}%)")
        console.print(f"    Average record age: [bold]{decay_report.get('average_age_days', 'N/A')}[/bold] days\n")

    # 10. Report
    render_before_after(before_profile, df, dedup_stats)

    # 11. Outputs: everything goes to one folder unless a path was given
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dashboard_path = Path(dashboard) if dashboard else out_dir / "dashboard.html"
    dashboard_path.parent.mkdir(parents=True, exist_ok=True)
    generate_dashboard(
        df=df,
        before_profile=before_profile,
        dedup_stats=dedup_stats,
        audit_summary=audit.summary,
        decay_report=decay_report,
        output_path=dashboard_path,
    )
    console.print(f"\n[bold green]Dashboard:[/bold green] {dashboard_path.resolve().as_uri()}")

    export_path = Path(output) if output else out_dir / f"cleaned_{Path(input_file).stem}.csv"
    _write_table(df, export_path)
    console.print(f"[bold green]Cleaned list:[/bold green] {export_path}")

    review_pairs = dedup_stats.get("review_queue") or []
    if review_pairs:
        review_path = out_dir / "review_queue.json"
        review_path.write_text(json.dumps(review_pairs, indent=2, default=str), encoding="utf-8")
        console.print(f"[bold green]Review queue:[/bold green] {review_path} ({len(review_pairs)} pairs to check by hand)")

    audit_path = Path(audit_out) if audit_out else out_dir / "audit_log.json"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    if audit_path.suffix.lower() == ".json":
        audit.export_json(audit_path)
    else:
        audit.export_csv(audit_path)
    console.print(f"[bold green]Audit log:[/bold green] {audit_path}")

    # Summary
    if notes:
        console.print("\n[bold]Optional steps that were off or could not run:[/bold]")
        for note in notes:
            if note:
                console.print(f"  - {note}")
    console.print(f"\n[dim]Pipeline complete. {audit.summary['total_changes']} total mutations tracked.[/dim]\n")


@app.command()
def profile(
    input_file: Path = typer.Argument(..., help="Path to input data file"),
    sample: int | None = typer.Option(None, "--sample", "-s", help="Only profile first N rows"),
):
    """Profile a dataset without transforming it."""
    df = _load_or_exit(input_file, sample)
    prof = profile_dataset(df)
    render_profile_summary(prof)


@app.command()
def score(
    input_file: Path = typer.Argument(..., help="Path to input data file"),
    config: Path | None = typer.Option(None, "--config", "-c", help="Path to config YAML"),
):
    """Score an already-cleaned dataset for AI-readiness."""
    cfg = _load_config_or_exit(config)
    df = _load_or_exit(input_file)
    df = score_dataset(df, cfg)
    render_scoring_summary(df)


@app.command()
def validate(
    input_file: Path = typer.Argument(..., help="Path to input data file"),
    output: Path | None = typer.Option(None, "--output", "-o", help="Path to write validated output"),
    smtp: bool = typer.Option(False, "--smtp", help="Also probe each mailbox over SMTP (slow, often blocked on port 25)"),
):
    """Validate emails in a dataset (syntax, MX, role-based, disposable)."""
    audit = reset_audit_log()
    df = _load_or_exit(input_file)
    console.print(f"Validating {len(df)} records...")
    df = validate_dataframe(df, audit, skip_smtp=not smtp)
    info = df.attrs.get("validation", {})

    if "email_category" in df.columns:
        console.print("\nResults:")
        for cat, count in df["email_category"].value_counts().items():
            console.print(f"  {cat}: {count}")
    console.print(f"\n{info.get('note', '')}")

    if output:
        _write_table(df, Path(output))
        console.print(f"\nExported to: {output}")


@app.command()
def monitor(
    input_file: Path = typer.Argument(..., help="Path to input data file"),
    config: Path | None = typer.Option(None, "--config", "-c", help="Path to config YAML"),
    threshold: int = typer.Option(90, "--threshold", "-t", help="Staleness threshold in days"),
):
    """Check dataset freshness and flag stale/decaying records."""
    _load_config_or_exit(config)
    df = _load_or_exit(input_file)
    df = detect_stale_records(df, threshold_days=threshold)
    report = generate_decay_report(df)

    console.print("\n[bold]Freshness Report[/bold]")
    if df.attrs.get("monitor", {}).get("date_column") is None:
        console.print("  [yellow]No last-modified or created date column found: every record counts as stale.[/yellow]")
    console.print(f"  Total records: {report['total_records']}")
    console.print(f"  Stale (>{threshold}d): [yellow]{report['stale_records']}[/yellow] ({report['stale_percentage']}%)")
    console.print(f"  Avg age: {report.get('average_age_days', 'N/A')} days")
    console.print("\n  Risk distribution:")
    for level, count in report.get("risk_distribution", {}).items():
        console.print(f"    {level}: {count}")


@app.command()
def sample(
    output: Path = typer.Argument(Path("sample_leads.csv"), help="Where to write the sample list"),
):
    """Write the bundled fictional sample list (200 messy records) to a file."""
    from engine.sample import write_sample

    path = write_sample(output)
    console.print(f"Wrote {path}")


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", "--host", help="Address to listen on (0.0.0.0 to accept other machines)"),
    port: int = typer.Option(8000, "--port", "-p", help="Port to listen on"),
):
    """Start the web app. Open the address it prints in a browser."""
    import socket

    import uvicorn

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        try:
            probe.bind((host, port))
        except OSError:
            _fail(f"Port {port} is already in use. Pick another one, for example: forge serve --port {port + 1}")

    shown = "localhost" if host in ("127.0.0.1", "0.0.0.0") else host
    console.print(f"Forge is running at [bold]http://{shown}:{port}[/bold]  (press Ctrl+C to stop)")
    uvicorn.run("engine.web.app:app", host=host, port=port, log_level="warning")


if __name__ == "__main__":
    _use_utf8_output()
    app()
