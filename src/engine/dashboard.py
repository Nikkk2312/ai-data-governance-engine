"""HTML dashboard generator: writes one standalone local HTML page with the pipeline results.

Every value that comes from the data (cell values, column names, category
names, numbers from the report dicts) is HTML-escaped before it goes into
the page. A number that cannot be worked out, such as an average over an
empty list, is shown as "n/a".
"""

from __future__ import annotations

import html
import math
from datetime import datetime
from pathlib import Path

import pandas as pd


def _esc(value) -> str:
    """Text made safe for HTML. Everything that comes from the data goes through this."""
    return html.escape(str(value), quote=True)


def _number(value) -> float | None:
    """The value as a finite float, or None when it is missing or not a number."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _mean(series: pd.Series) -> float | None:
    """Average of a column, or None when there is nothing to average."""
    number = _number(pd.to_numeric(series, errors="coerce").mean())
    return None if number is None else round(number, 3)


def _percent_text(fraction, digits: int = 0) -> str:
    """A 0 to 1 fraction as "85%" or "85.2%", or "n/a"."""
    number = _number(fraction)
    if number is None:
        return "n/a"
    return f"{round(number * 100, digits) if digits else round(number * 100)}%"


def _bar_width(fraction) -> str:
    """A 0 to 1 fraction as a bar width between 0 and 100."""
    number = _number(fraction)
    if number is None:
        return "0"
    return str(round(min(max(number, 0.0), 1.0) * 100, 1))


def _is_missing(value) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _get_category_color(category: str) -> str:
    colors = {
        "valid": "metric-green",
        "invalid": "metric-red",
        "catch-all": "metric-yellow",
        "unknown": "metric-yellow",
        "role-based": "metric-yellow",
        "disposable": "metric-red",
        "risky": "metric-yellow",
    }
    return colors.get(category, "")


def _build_table_headers(df: pd.DataFrame) -> str:
    display_cols = _get_display_cols(df)
    return "".join("<th>" + _esc(col) + "</th>" for col in display_cols)


def _get_display_cols(df: pd.DataFrame) -> list[str]:
    priority_cols = ["first_name", "last_name", "email", "company", "domain_canonical",
                     "title", "seniority", "email_category", "composite", "tier"]
    display_cols = [col for col in priority_cols if col in df.columns]
    return display_cols[:10]


def _build_table_rows(df: pd.DataFrame, max_rows: int = 20) -> str:
    display_cols = _get_display_cols(df)
    sample = df.head(max_rows)
    values = {}
    for col in display_cols:
        column = sample[col]
        if isinstance(column, pd.DataFrame):  # repeated column name: show the first
            column = column.iloc[:, 0]
        values[col] = column.tolist()

    rows = []
    for position in range(len(sample)):
        cells = []
        for col in display_cols:
            val = values[col][position]
            if _is_missing(val):
                cell = '<span style="color:#4b5563">-</span>'
            elif col == "tier":
                color_map = {"AI-Ready": "badge-green", "Needs Work": "badge-yellow", "Not AI-Ready": "badge-red"}
                color_class = color_map.get(str(val), "")
                cell = '<span class="badge ' + color_class + '">' + _esc(val) + '</span>'
            elif col == "composite":
                number = _number(val)
                cell = f"{number:.2f}" if number is not None else _esc(str(val)[:40])
            elif col == "email_category":
                color_class = _get_category_color(str(val)).replace("metric-", "badge-")
                cell = '<span class="badge ' + color_class + '">' + _esc(val) + '</span>'
            else:
                cell = _esc(str(val)[:40])
            cells.append("<td>" + cell + "</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return "\n".join(rows)


def _build_dimension_rows(dimensions: dict) -> str:
    rows = []
    for dim, score in dimensions.items():
        row = (
            '<div class="dimension-row">'
            '<span class="dimension-label">' + _esc(str(dim).capitalize()) + '</span>'
            '<div class="dimension-bar-wrap"><div class="dimension-bar" style="width: '
            + _bar_width(score) + '%"></div></div>'
            '<span class="dimension-score">' + _percent_text(score) + '</span>'
            '</div>'
        )
        rows.append(row)
    return "\n".join(rows)


def _build_field_rows(field_stats: list[dict]) -> str:
    rows = []
    for fs in field_stats:
        fill = _number(fs.get("fill_rate"))
        level = fill if fill is not None else 0.0
        bar_color = "bar-green" if level >= 0.9 else ("bar-yellow" if level >= 0.6 else "bar-red")
        row = (
            "<tr>"
            "<td>" + _esc(fs.get("field", "")) + "</td>"
            "<td>" + _percent_text(fill) + "</td>"
            '<td><div class="bar-container" style="min-width:150px">'
            '<div class="bar ' + bar_color + '" style="width:' + _bar_width(fill) + '%"></div>'
            "</div></td>"
            "</tr>"
        )
        rows.append(row)
    return "\n".join(rows)


def _build_validation_cards(validation_stats: dict) -> str:
    cards = []
    for cat, count in validation_stats.items():
        color = _get_category_color(str(cat))
        card = (
            '<div class="card"><h3>' + _esc(cat) + '</h3>'
            '<div class="metric ' + color + '">' + _esc(count) + '</div></div>'
        )
        cards.append(card)
    return "".join(cards)


def generate_dashboard(
    df: pd.DataFrame,
    before_profile: dict,
    dedup_stats: dict,
    audit_summary: dict,
    decay_report: dict | None = None,
    output_path: str | Path = "dashboard.html",
) -> Path:
    """Generate a standalone HTML dashboard with all pipeline results.

    All text taken from the data is HTML-escaped. Averages that cannot be
    worked out (an empty frame, a missing score column) are shown as "n/a".
    """
    output_path = Path(output_path)

    total_after = len(df)
    total_before = before_profile.get("total_records", total_after)

    # Tier distribution
    tier_data = {"AI-Ready": 0, "Needs Work": 0, "Not AI-Ready": 0}
    if "tier" in df.columns:
        counts = df["tier"].value_counts().to_dict()
        for k, v in counts.items():
            if k in tier_data:
                tier_data[k] = int(v)

    # Score dimensions
    dimensions = {}
    for dim in ["completeness", "consistency", "connectedness", "currentness"]:
        if dim in df.columns:
            dimensions[dim] = _mean(df[dim])

    # None when there is no composite column or no rows: shown as "n/a", never as 0%
    composite_avg = _mean(df["composite"]) if "composite" in df.columns else None

    # Field fill rates
    field_stats = []
    for col_name, stats in before_profile.get("columns", {}).items():
        field_stats.append({"field": col_name, "fill_rate": (stats or {}).get("fill_rate")})

    # Validation stats
    validation_stats = {}
    if "email_category" in df.columns:
        validation_stats = df["email_category"].value_counts().to_dict()

    decay_data = decay_report or {}

    # Determine colors
    if composite_avg is None:
        composite_color = ""
        composite_bar_color = "bar-red"
    else:
        composite_color = "metric-green" if composite_avg >= 0.8 else ("metric-yellow" if composite_avg >= 0.5 else "metric-red")
        composite_bar_color = "bar-green" if composite_avg >= 0.8 else ("bar-yellow" if composite_avg >= 0.5 else "bar-red")
    composite_text = _percent_text(composite_avg, 1)
    composite_text_whole = _percent_text(composite_avg)
    composite_width = _bar_width(composite_avg)

    # Tier bar widths
    tier_ai_width = str(round(tier_data["AI-Ready"] / max(total_after, 1) * 100, 1))
    tier_nw_width = str(round(tier_data["Needs Work"] / max(total_after, 1) * 100, 1))
    tier_nr_width = str(round(tier_data["Not AI-Ready"] / max(total_after, 1) * 100, 1))

    # Build sections
    dimension_rows = _build_dimension_rows(dimensions)
    field_rows = _build_field_rows(field_stats)
    table_headers = _build_table_headers(df)
    table_rows = _build_table_rows(df)
    validation_cards = _build_validation_cards(validation_stats) if validation_stats else ""

    # Validation section
    validation_section = ""
    if validation_stats:
        validation_section = (
            '<div class="section">'
            '<div class="section-title">Email Validation Results</div>'
            '<div class="grid">' + validation_cards + '</div>'
            '</div>'
        )

    # Decay section
    decay_section = ""
    if decay_data:
        decay_section = (
            '<div class="section">'
            '<div class="section-title">Freshness &amp; Decay Monitor</div>'
            '<div class="grid">'
            '<div class="card"><h3>Stale Records (&gt;90 days)</h3>'
            '<div class="metric metric-red">' + _esc(decay_data.get("stale_records", 0)) + '</div>'
            '<div class="metric-sub">' + _esc(decay_data.get("stale_percentage", 0)) + '% of dataset</div></div>'
            '<div class="card"><h3>Average Record Age</h3>'
            '<div class="metric">' + _esc(decay_data.get("average_age_days", "N/A")) + '</div>'
            '<div class="metric-sub">days since last update</div></div>'
            '<div class="card"><h3>90-Day Cliff Breached</h3>'
            '<div class="metric metric-yellow">' + _esc(decay_data.get("90_day_cliff_breached", 0)) + '</div>'
            '<div class="metric-sub">records at risk</div></div>'
            '</div></div>'
        )

    generated_time = datetime.now().strftime("%B %d, %Y at %H:%M")
    by_type = audit_summary.get("by_type") or {}
    try:
        removed_text = total_before - total_after
    except TypeError:
        removed_text = "n/a"

    html = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI-Data Governance Engine - Pipeline Dashboard</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: #0f1117;
            color: #e4e4e7;
            padding: 24px;
            line-height: 1.6;
        }
        .header {
            text-align: center;
            margin-bottom: 32px;
            padding: 24px;
            background: linear-gradient(135deg, #1a1b2e 0%, #16213e 100%);
            border-radius: 12px;
            border: 1px solid #2d2d3f;
        }
        .header h1 {
            font-size: 1.8rem;
            background: linear-gradient(90deg, #60a5fa, #a78bfa);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 8px;
        }
        .header p { color: #9ca3af; font-size: 0.9rem; }
        .grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
            gap: 16px;
            margin-bottom: 24px;
        }
        .card {
            background: #1a1b2e;
            border: 1px solid #2d2d3f;
            border-radius: 12px;
            padding: 20px;
        }
        .card h3 {
            font-size: 0.85rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #9ca3af;
            margin-bottom: 12px;
        }
        .metric {
            font-size: 2.2rem;
            font-weight: 700;
            color: #fff;
        }
        .metric-sub { font-size: 0.85rem; color: #6b7280; margin-top: 4px; }
        .metric-green { color: #34d399; }
        .metric-yellow { color: #fbbf24; }
        .metric-red { color: #f87171; }
        .metric-blue { color: #60a5fa; }
        .bar-container {
            width: 100%;
            height: 8px;
            background: #2d2d3f;
            border-radius: 4px;
            margin: 8px 0;
            overflow: hidden;
        }
        .bar {
            height: 100%;
            border-radius: 4px;
            transition: width 0.5s ease;
        }
        .bar-green { background: linear-gradient(90deg, #34d399, #10b981); }
        .bar-yellow { background: linear-gradient(90deg, #fbbf24, #f59e0b); }
        .bar-red { background: linear-gradient(90deg, #f87171, #ef4444); }
        .bar-blue { background: linear-gradient(90deg, #60a5fa, #3b82f6); }
        .tier-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 8px 0;
            border-bottom: 1px solid #2d2d3f;
        }
        .tier-row:last-child { border-bottom: none; }
        .tier-label { font-size: 0.9rem; }
        .tier-count { font-weight: 600; font-size: 1.1rem; }
        .dimension-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 10px 0;
        }
        .dimension-label { font-size: 0.9rem; min-width: 120px; }
        .dimension-bar-wrap {
            flex: 1;
            margin: 0 12px;
            height: 6px;
            background: #2d2d3f;
            border-radius: 3px;
            overflow: hidden;
        }
        .dimension-bar {
            height: 100%;
            background: linear-gradient(90deg, #60a5fa, #a78bfa);
            border-radius: 3px;
        }
        .dimension-score { font-weight: 600; min-width: 50px; text-align: right; }
        .table-wrap {
            overflow-x: auto;
            margin-top: 12px;
        }
        table {
            width: 100%;
            border-collapse: collapse;
            font-size: 0.85rem;
        }
        th {
            text-align: left;
            padding: 10px 12px;
            background: #1e1f33;
            color: #9ca3af;
            font-weight: 500;
            text-transform: uppercase;
            font-size: 0.75rem;
            letter-spacing: 0.05em;
        }
        td {
            padding: 10px 12px;
            border-bottom: 1px solid #2d2d3f;
        }
        tr:hover td { background: #1e1f33; }
        .badge {
            display: inline-block;
            padding: 2px 8px;
            border-radius: 4px;
            font-size: 0.75rem;
            font-weight: 500;
        }
        .badge-green { background: #064e3b; color: #34d399; }
        .badge-yellow { background: #78350f; color: #fbbf24; }
        .badge-red { background: #7f1d1d; color: #f87171; }
        .section {
            margin-bottom: 24px;
        }
        .section-title {
            font-size: 1.1rem;
            font-weight: 600;
            margin-bottom: 16px;
            padding-bottom: 8px;
            border-bottom: 1px solid #2d2d3f;
        }
        .audit-summary {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
            gap: 12px;
        }
        .audit-item {
            text-align: center;
            padding: 12px;
            background: #16182a;
            border-radius: 8px;
        }
        .audit-item .num { font-size: 1.5rem; font-weight: 700; color: #a78bfa; }
        .audit-item .label { font-size: 0.75rem; color: #9ca3af; margin-top: 4px; }
        .footer {
            text-align: center;
            padding: 24px;
            color: #6b7280;
            font-size: 0.8rem;
            border-top: 1px solid #2d2d3f;
            margin-top: 32px;
        }
    </style>
</head>
<body>
    <div class="header">
        <h1>AI-Ready Data Governance Engine</h1>
        <p>Pipeline Report - Generated """ + generated_time + """</p>
    </div>

    <!-- KPI Cards -->
    <div class="grid">
        <div class="card">
            <h3>Records Processed</h3>
            <div class="metric">""" + _esc(total_before) + """</div>
            <div class="metric-sub">Input records ingested</div>
        </div>
        <div class="card">
            <h3>Duplicates Resolved</h3>
            <div class="metric metric-green">""" + _esc(dedup_stats.get('records_merged', 0)) + """</div>
            <div class="metric-sub">""" + _esc(dedup_stats.get('exact_duplicate_clusters', 0)) + """ exact + """ + _esc(dedup_stats.get('fuzzy_duplicate_pairs', 0)) + """ fuzzy clusters</div>
        </div>
        <div class="card">
            <h3>Clean Records Output</h3>
            <div class="metric metric-blue">""" + str(total_after) + """</div>
            <div class="metric-sub">""" + _esc(removed_text) + """ removed as duplicates</div>
        </div>
        <div class="card">
            <h3>Composite AI-Readiness</h3>
            <div class="metric """ + composite_color + """">""" + composite_text + """</div>
            <div class="bar-container"><div class="bar """ + composite_bar_color + """" style="width: """ + composite_width + """%"></div></div>
        </div>
    </div>

    <!-- Tier Distribution & Dimensions -->
    <div class="grid">
        <div class="card">
            <h3>Readiness Tier Distribution</h3>
            <div class="tier-row">
                <span class="tier-label">AI-Ready (80+)</span>
                <span class="tier-count metric-green">""" + str(tier_data['AI-Ready']) + """</span>
            </div>
            <div class="bar-container"><div class="bar bar-green" style="width: """ + tier_ai_width + """%"></div></div>
            <div class="tier-row">
                <span class="tier-label">Needs Work (50-79)</span>
                <span class="tier-count metric-yellow">""" + str(tier_data['Needs Work']) + """</span>
            </div>
            <div class="bar-container"><div class="bar bar-yellow" style="width: """ + tier_nw_width + """%"></div></div>
            <div class="tier-row">
                <span class="tier-label">Not AI-Ready (&lt;50)</span>
                <span class="tier-count metric-red">""" + str(tier_data['Not AI-Ready']) + """</span>
            </div>
            <div class="bar-container"><div class="bar bar-red" style="width: """ + tier_nr_width + """%"></div></div>
        </div>
        <div class="card">
            <h3>4-C Rubric Breakdown</h3>
            """ + dimension_rows + """
            <div class="dimension-row" style="border-top: 1px solid #2d2d3f; margin-top: 8px; padding-top: 12px;">
                <span class="dimension-label"><strong>Composite</strong></span>
                <div class="dimension-bar-wrap"><div class="dimension-bar" style="width: """ + composite_width + """%; background: linear-gradient(90deg, #34d399, #10b981);"></div></div>
                <span class="dimension-score"><strong>""" + composite_text_whole + """</strong></span>
            </div>
        </div>
    </div>

    <!-- Audit Log Summary -->
    <div class="section">
        <div class="section-title">Audit Trail Summary</div>
        <div class="audit-summary">
            <div class="audit-item">
                <div class="num">""" + _esc(audit_summary.get('total_changes', 0)) + """</div>
                <div class="label">Total Mutations</div>
            </div>
            <div class="audit-item">
                <div class="num">""" + _esc(audit_summary.get('unique_records_affected', 0)) + """</div>
                <div class="label">Records Affected</div>
            </div>
            <div class="audit-item">
                <div class="num">""" + _esc(audit_summary.get('unique_fields_affected', 0)) + """</div>
                <div class="label">Fields Modified</div>
            </div>
            <div class="audit-item">
                <div class="num">""" + _esc(by_type.get('normalize', 0)) + """</div>
                <div class="label">Normalizations</div>
            </div>
            <div class="audit-item">
                <div class="num">""" + _esc(by_type.get('validate', 0)) + """</div>
                <div class="label">Validations</div>
            </div>
            <div class="audit-item">
                <div class="num">""" + _esc(by_type.get('enrich', 0)) + """</div>
                <div class="label">Enrichments</div>
            </div>
        </div>
    </div>

    """ + validation_section + """

    """ + decay_section + """

    <!-- Field Completeness -->
    <div class="section">
        <div class="section-title">Field Completeness (Before)</div>
        <div class="table-wrap">
            <table>
                <thead>
                    <tr><th>Field</th><th>Fill Rate</th><th></th></tr>
                </thead>
                <tbody>
                    """ + field_rows + """
                </tbody>
            </table>
        </div>
    </div>

    <!-- Records Table -->
    <div class="section">
        <div class="section-title">Sample Records (Top 20)</div>
        <div class="table-wrap">
            <table>
                <thead>
                    <tr>""" + table_headers + """</tr>
                </thead>
                <tbody>
                    """ + table_rows + """
                </tbody>
            </table>
        </div>
    </div>

    <div class="footer">
        <p>AI-Ready Data &amp; Enrichment Governance Engine v0.1.0</p>
        <p>Open-source GTM data quality pipeline</p>
    </div>
</body>
</html>"""

    output_path.write_text(html, encoding="utf-8")
    return output_path
