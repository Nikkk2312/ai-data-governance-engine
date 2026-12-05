"""Reporting module: before/after impact reports and summary stats."""

from __future__ import annotations

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

import pandas as pd


console = Console(force_terminal=True)


def _average(series: pd.Series) -> float:
    """The mean of a score column. No values (an empty dataset, or all missing) gives 0.0."""
    mean = pd.to_numeric(series, errors="coerce").mean()
    return float(mean) if pd.notna(mean) else 0.0


def _bar_length(score: float, width: int = 20) -> int:
    """How many of ``width`` bar cells a 0-1 score fills."""
    return max(0, min(width, int(score * width)))


def render_profile_summary(profile: dict, title: str = "Dataset Profile") -> None:
    """Render dataset profiling results."""
    table = Table(title=title, show_lines=True)
    table.add_column("Field", style="cyan")
    table.add_column("Fill Rate", justify="right")
    table.add_column("Distinct", justify="right")
    table.add_column("Nulls", justify="right")
    table.add_column("Anomalies", style="yellow")

    for col_name, stats in profile["columns"].items():
        fill_pct = f"{stats['fill_rate'] * 100:.1f}%"
        anomalies = ", ".join(stats.get("anomalies", [])) or "-"
        table.add_row(
            col_name,
            fill_pct,
            str(stats["distinct_values"]),
            str(stats["null_count"]),
            anomalies,
        )

    console.print(table)
    console.print(f"\n  Total records: [bold]{profile['total_records']}[/bold] | Fields: [bold]{profile['total_fields']}[/bold]\n")


def render_dedup_stats(stats: dict) -> None:
    """Render deduplication results."""
    panel_content = (
        f"Records before:          [bold]{stats['records_before']}[/bold]\n"
        f"Exact duplicate clusters: [bold red]{stats['exact_duplicate_clusters']}[/bold red]\n"
        f"Fuzzy duplicate pairs:    [bold red]{stats['fuzzy_duplicate_pairs']}[/bold red]\n"
        f"Records merged/removed:   [bold green]{stats['records_merged']}[/bold green]\n"
        f"Records after:           [bold]{stats['records_after']}[/bold]"
    )
    console.print(Panel(panel_content, title="Deduplication Results", border_style="blue"))


def render_scoring_summary(df: pd.DataFrame) -> None:
    """Render AI-readiness scoring distribution."""
    if "tier" not in df.columns or "composite" not in df.columns:
        console.print("[yellow]No scoring data available.[/yellow]")
        return

    tier_counts = df["tier"].value_counts()
    avg_score = _average(df["composite"])
    total = len(df)
    dimension_cols = ["completeness", "consistency", "connectedness", "currentness"]

    # Tier distribution
    table = Table(title="AI-Readiness Distribution", show_lines=True)
    table.add_column("Tier", style="bold")
    table.add_column("Count", justify="right")
    table.add_column("Percentage", justify="right")

    tier_styles = {"AI-Ready": "green", "Needs Work": "yellow", "Not AI-Ready": "red"}
    for tier_name in ["AI-Ready", "Needs Work", "Not AI-Ready"]:
        count = int(tier_counts.get(tier_name, 0))
        # An empty dataset has no percentages to show
        pct = f"{count / total * 100:.1f}%" if total > 0 else "-"
        style = tier_styles.get(tier_name, "white")
        table.add_row(f"[{style}]{tier_name}[/{style}]", str(count), pct)

    console.print(table)

    # Dimension breakdown
    dim_table = Table(title="Score Breakdown (avg)", show_lines=True)
    dim_table.add_column("Dimension", style="cyan")
    dim_table.add_column("Avg Score", justify="right")
    dim_table.add_column("Bar", min_width=20)

    for dim in dimension_cols:
        if dim in df.columns:
            avg = _average(df[dim])
            bar_len = _bar_length(avg)
            bar = "[green]" + "#" * bar_len + "[/green]" + "." * (20 - bar_len)
            dim_table.add_row(dim.capitalize(), f"{avg:.3f}", bar)

    dim_table.add_row("", "", "")
    composite_bar_len = _bar_length(avg_score)
    composite_bar = "[bold green]" + "#" * composite_bar_len + "[/bold green]" + "." * (20 - composite_bar_len)
    dim_table.add_row("[bold]COMPOSITE[/bold]", f"[bold]{avg_score:.3f}[/bold]", composite_bar)

    console.print(dim_table)


def render_before_after(before_profile: dict, after_df: pd.DataFrame, dedup_stats: dict) -> None:
    """Render the full before/after impact report."""
    console.print("\n")
    console.print(Panel(
        "[bold]AI-Ready Data Governance Engine: Pipeline Report[/bold]",
        style="bold blue",
    ))

    # Before stats
    total_before = before_profile["total_records"]
    avg_fill_before = sum(
        c["fill_rate"] for c in before_profile["columns"].values()
    ) / len(before_profile["columns"]) if before_profile["columns"] else 0

    # After stats
    total_after = len(after_df)
    records_cleaned = total_before - total_after

    summary = (
        f"[dim]{'-' * 40}[/dim]\n"
        f"  Records ingested:      [bold]{total_before}[/bold]\n"
        f"  Duplicates resolved:   [bold green]{dedup_stats['records_merged']}[/bold green]\n"
        f"  Records output:        [bold]{total_after}[/bold]\n"
        f"  Avg fill rate (before): [bold]{avg_fill_before * 100:.1f}%[/bold]\n"
        f"[dim]{'-' * 40}[/dim]"
    )
    console.print(Panel(summary, title="Summary", border_style="green"))

    # Scoring summary
    render_scoring_summary(after_df)

