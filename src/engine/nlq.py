"""Natural Language Query (NLQ) — ask questions about your data in plain English.

Translates natural language queries into DataFrame operations using pattern matching
and rule-based parsing. No external LLM required for basic queries.
"""

from __future__ import annotations

import json
import re

import pandas as pd


def _df_to_records(df: pd.DataFrame) -> list[dict]:
    """Safely convert DataFrame to list of dicts (handles NaN/Inf)."""
    return json.loads(df.to_json(orient="records", default_handler=str))


# Query patterns -> operations
QUERY_PATTERNS = [
    # Count queries
    (r"how many (records?|rows?|contacts?|leads?)", "count_all"),
    (r"how many .* (where|with|have|has|are) (.*)", "count_filtered"),
    (r"count (.*)", "count_filtered"),

    # Find/show queries
    (r"(find|show|get|list) (all )?(records?|rows?|contacts?|leads?) (where|with|that) (.*)", "filter"),
    (r"(find|show|get|list) (.*?) (records?|rows?|contacts?|leads?)", "filter"),
    (r"(find|show|get|list) (duplicates?|dups?)", "find_duplicates"),
    (r"(find|show|get|list) (stale|old|outdated)", "find_stale"),
    (r"(find|show|get|list) (invalid|bad) emails?", "find_invalid_emails"),
    (r"(find|show|get|list) (missing|empty|null|blank) (.*)", "find_missing"),

    # Top/bottom queries
    (r"top (\d+) (.*)", "top_n"),
    (r"bottom (\d+) (.*)", "bottom_n"),

    # Distribution/stats queries
    (r"(distribution|breakdown|group) (of|by) (.*)", "distribution"),
    (r"(average|avg|mean) (of )?(.*)", "average"),
    (r"(sum|total) (of )?(.*)", "sum_col"),

    # Quality queries
    (r"(what is|what's) the (health|quality) score", "health_score"),
    (r"(what|which) (columns?|fields?) (are|have) (the )?most (missing|null|empty)", "missing_columns"),
    (r"(what|which) (columns?|fields?) (are|have) (the )?most (duplicates?)", "duplicate_columns"),

    # Specific lookups
    (r"(who|what) is (.*?)(\?)?$", "lookup"),
]


def parse_query(query: str, df: pd.DataFrame) -> dict:
    """Parse a natural language query and return an execution plan."""
    query = query.strip().lower()

    for pattern, query_type in QUERY_PATTERNS:
        match = re.match(pattern, query)
        if match:
            return _build_plan(query_type, match, query, df)

    # Fallback: try to interpret as a filter
    return _fuzzy_interpret(query, df)


def execute_query(query: str, df: pd.DataFrame) -> dict:
    """Execute a natural language query against a DataFrame."""
    plan = parse_query(query, df)

    if plan["type"] == "error":
        return plan

    try:
        result = _execute_plan(plan, df)
        return result
    except Exception as e:
        return {"type": "error", "message": f"Query execution failed: {str(e)}"}


def _build_plan(query_type: str, match: re.Match, query: str, df: pd.DataFrame) -> dict:
    """Build an execution plan from a matched pattern."""
    if query_type == "count_all":
        return {"type": "count_all"}
    elif query_type == "count_filtered":
        condition = match.group(2) if match.lastindex >= 2 else match.group(1)
        return {"type": "count_filtered", "condition": condition}
    elif query_type == "filter":
        condition = match.group(match.lastindex)
        return {"type": "filter", "condition": condition}
    elif query_type == "find_duplicates":
        return {"type": "find_duplicates"}
    elif query_type == "find_stale":
        return {"type": "find_stale"}
    elif query_type == "find_invalid_emails":
        return {"type": "find_invalid_emails"}
    elif query_type == "find_missing":
        field = match.group(3)
        return {"type": "find_missing", "field": field}
    elif query_type == "top_n":
        n = int(match.group(1))
        context = match.group(2)
        return {"type": "top_n", "n": n, "context": context}
    elif query_type == "bottom_n":
        n = int(match.group(1))
        context = match.group(2)
        return {"type": "bottom_n", "n": n, "context": context}
    elif query_type == "distribution":
        field = match.group(3)
        return {"type": "distribution", "field": field}
    elif query_type == "average":
        field = match.group(3)
        return {"type": "average", "field": field}
    elif query_type == "sum_col":
        field = match.group(3)
        return {"type": "sum", "field": field}
    elif query_type == "health_score":
        return {"type": "health_score"}
    elif query_type == "missing_columns":
        return {"type": "missing_columns"}
    elif query_type == "duplicate_columns":
        return {"type": "duplicate_columns"}
    elif query_type == "lookup":
        entity = match.group(2)
        return {"type": "lookup", "entity": entity}
    return {"type": "error", "message": "Could not parse query"}


def _resolve_field(field_hint: str, df: pd.DataFrame) -> str | None:
    """Fuzzy-match a field name from a natural language hint."""
    field_hint = field_hint.strip().lower()

    # Direct match
    for col in df.columns:
        if col.lower() == field_hint:
            return col

    # Partial match
    for col in df.columns:
        if field_hint in col.lower() or col.lower() in field_hint:
            return col

    # Common aliases
    aliases = {
        "email": ["email", "email_normalized", "email_address"],
        "name": ["full_name", "first_name", "last_name", "name"],
        "company": ["company", "company_name", "organization"],
        "title": ["title", "job_title", "position"],
        "phone": ["phone", "phone_e164", "phone_number"],
        "industry": ["industry", "sector"],
        "country": ["country", "country_name"],
        "score": ["icp_score", "health_score", "deliverability_score"],
        "tier": ["icp_tier"],
    }

    for alias, candidates in aliases.items():
        if alias in field_hint:
            for candidate in candidates:
                if candidate in df.columns:
                    return candidate

    return None


def _parse_condition(condition: str, df: pd.DataFrame) -> pd.Series | None:
    """Parse a natural language condition into a boolean mask."""
    condition = condition.strip().lower()

    # "field = value" or "field is value"
    eq_match = re.match(r"(.+?)\s*(=|is|equals?|==)\s*(.+)", condition)
    if eq_match:
        field = _resolve_field(eq_match.group(1), df)
        value = eq_match.group(3).strip().strip("'\"")
        if field:
            return df[field].astype(str).str.lower() == value.lower()

    # "field contains value"
    contains_match = re.match(r"(.+?)\s*(contains?|includes?|has)\s*(.+)", condition)
    if contains_match:
        field = _resolve_field(contains_match.group(1), df)
        value = contains_match.group(3).strip().strip("'\"")
        if field:
            return df[field].astype(str).str.lower().str.contains(value.lower(), na=False)

    # "field > value" or "field < value"
    cmp_match = re.match(r"(.+?)\s*(>|<|>=|<=)\s*(\d+\.?\d*)", condition)
    if cmp_match:
        field = _resolve_field(cmp_match.group(1), df)
        op = cmp_match.group(2)
        value = float(cmp_match.group(3))
        if field and pd.api.types.is_numeric_dtype(df[field]):
            if op == ">":
                return df[field] > value
            elif op == "<":
                return df[field] < value
            elif op == ">=":
                return df[field] >= value
            elif op == "<=":
                return df[field] <= value

    # "missing/null/empty field"
    missing_match = re.match(r"(missing|null|empty|blank|no)\s+(.+)", condition)
    if missing_match:
        field = _resolve_field(missing_match.group(2), df)
        if field:
            return df[field].isna() | (df[field].astype(str).str.strip() == "")

    # "invalid email" shorthand
    if "invalid" in condition and "email" in condition:
        if "email_category" in df.columns:
            return df["email_category"] == "invalid"

    # "stale" shorthand
    if "stale" in condition:
        if "is_stale" in df.columns:
            return df["is_stale"] == True

    # Try as a single field value filter
    for col in df.columns:
        if condition in df[col].astype(str).str.lower().values:
            return df[col].astype(str).str.lower() == condition

    return None


def _execute_plan(plan: dict, df: pd.DataFrame) -> dict:
    """Execute a query plan."""
    plan_type = plan["type"]

    if plan_type == "count_all":
        return {"type": "answer", "answer": f"{len(df)} records", "value": len(df)}

    elif plan_type == "count_filtered":
        mask = _parse_condition(plan["condition"], df)
        if mask is not None:
            count = int(mask.sum())
            return {"type": "answer", "answer": f"{count} records match", "value": count}
        return {"type": "error", "message": f"Could not understand condition: {plan['condition']}"}

    elif plan_type == "filter":
        mask = _parse_condition(plan["condition"], df)
        if mask is not None:
            filtered = df[mask]
            return {
                "type": "table",
                "answer": f"{len(filtered)} records found",
                "count": len(filtered),
                "data": _df_to_records(filtered.head(20)),
            }
        return {"type": "error", "message": f"Could not understand filter: {plan['condition']}"}

    elif plan_type == "find_duplicates":
        email_col = _resolve_field("email", df)
        if email_col:
            dupes = df[df.duplicated(subset=[email_col], keep=False)]
            return {
                "type": "table",
                "answer": f"{len(dupes)} duplicate records found",
                "count": len(dupes),
                "data": _df_to_records(dupes.head(20)),
            }
        return {"type": "answer", "answer": "No email column found for duplicate detection"}

    elif plan_type == "find_stale":
        if "is_stale" in df.columns:
            stale = df[df["is_stale"] == True]
            return {
                "type": "table",
                "answer": f"{len(stale)} stale records",
                "count": len(stale),
                "data": _df_to_records(stale.head(20)),
            }
        return {"type": "answer", "answer": "Run the staleness detection stage first"}

    elif plan_type == "find_invalid_emails":
        if "email_category" in df.columns:
            invalid = df[df["email_category"] == "invalid"]
            return {
                "type": "table",
                "answer": f"{len(invalid)} invalid emails",
                "count": len(invalid),
                "data": _df_to_records(invalid.head(20)),
            }
        return {"type": "answer", "answer": "Run email validation stage first"}

    elif plan_type == "find_missing":
        field = _resolve_field(plan["field"], df)
        if field:
            missing = df[df[field].isna() | (df[field].astype(str).str.strip() == "")]
            return {
                "type": "table",
                "answer": f"{len(missing)} records with missing {field}",
                "count": len(missing),
                "data": _df_to_records(missing.head(20)),
            }
        return {"type": "error", "message": f"Field '{plan['field']}' not found"}

    elif plan_type == "distribution":
        field = _resolve_field(plan["field"], df)
        if field:
            dist = df[field].value_counts().head(20).to_dict()
            return {
                "type": "distribution",
                "answer": f"Distribution of {field} ({len(dist)} unique values)",
                "field": field,
                "distribution": {str(k): int(v) for k, v in dist.items()},
            }
        return {"type": "error", "message": f"Field '{plan['field']}' not found"}

    elif plan_type == "average":
        field = _resolve_field(plan["field"], df)
        if field and pd.api.types.is_numeric_dtype(df[field]):
            avg = float(df[field].mean())
            return {"type": "answer", "answer": f"Average {field}: {avg:.2f}", "value": avg}
        return {"type": "error", "message": f"Cannot compute average for '{plan['field']}'"}

    elif plan_type == "sum":
        field = _resolve_field(plan["field"], df)
        if field and pd.api.types.is_numeric_dtype(df[field]):
            total = float(df[field].sum())
            return {"type": "answer", "answer": f"Sum of {field}: {total:.2f}", "value": total}
        return {"type": "error", "message": f"Cannot compute sum for '{plan['field']}'"}

    elif plan_type == "health_score":
        from engine.health import compute_health_score
        score = compute_health_score(df)
        return {"type": "answer", "answer": f"Health Score: {score['score']}/100 (Grade: {score['grade']})", "value": score}

    elif plan_type == "missing_columns":
        null_rates = df.isna().mean().sort_values(ascending=False)
        top_missing = null_rates[null_rates > 0].head(10)
        return {
            "type": "distribution",
            "answer": f"{len(top_missing)} columns with missing data",
            "distribution": {col: f"{rate:.0%}" for col, rate in top_missing.items()},
        }

    elif plan_type == "duplicate_columns":
        dup_counts = {}
        for col in df.columns:
            dups = df[col].duplicated().sum()
            if dups > 0:
                dup_counts[col] = int(dups)
        sorted_dups = dict(sorted(dup_counts.items(), key=lambda x: x[1], reverse=True)[:10])
        return {
            "type": "distribution",
            "answer": "Columns with most duplicate values",
            "distribution": sorted_dups,
        }

    elif plan_type == "lookup":
        entity = plan["entity"]
        # Try email lookup
        email_col = _resolve_field("email", df)
        if email_col:
            matches = df[df[email_col].astype(str).str.lower().str.contains(entity, na=False)]
            if len(matches) > 0:
                return {
                    "type": "table",
                    "answer": f"Found {len(matches)} matches for '{entity}'",
                    "count": len(matches),
                    "data": _df_to_records(matches.head(5)),
                }
        # Try name lookup
        name_col = _resolve_field("name", df)
        if name_col:
            matches = df[df[name_col].astype(str).str.lower().str.contains(entity, na=False)]
            if len(matches) > 0:
                return {
                    "type": "table",
                    "answer": f"Found {len(matches)} matches for '{entity}'",
                    "count": len(matches),
                    "data": _df_to_records(matches.head(5)),
                }
        return {"type": "answer", "answer": f"No results for '{entity}'"}

    elif plan_type == "top_n":
        n = plan["n"]
        field = _resolve_field(plan["context"], df)
        if field and pd.api.types.is_numeric_dtype(df[field]):
            top = df.nlargest(n, field)
            return {
                "type": "table",
                "answer": f"Top {n} by {field}",
                "count": len(top),
                "data": _df_to_records(top),
            }
        return {"type": "error", "message": f"Cannot rank by '{plan['context']}'"}

    elif plan_type == "bottom_n":
        n = plan["n"]
        field = _resolve_field(plan["context"], df)
        if field and pd.api.types.is_numeric_dtype(df[field]):
            bottom = df.nsmallest(n, field)
            return {
                "type": "table",
                "answer": f"Bottom {n} by {field}",
                "count": len(bottom),
                "data": _df_to_records(bottom),
            }
        return {"type": "error", "message": f"Cannot rank by '{plan['context']}'"}

    return {"type": "error", "message": "Unknown query type"}


def _fuzzy_interpret(query: str, df: pd.DataFrame) -> dict:
    """Fallback: try to interpret query as a simple operation."""
    # Check if it's just a column name -> show distribution
    field = _resolve_field(query, df)
    if field:
        return {"type": "distribution", "field": field}

    # Check if it looks like a filter
    if any(word in query for word in ["where", "with", "has", "are", "is"]):
        return {"type": "filter", "condition": query}

    return {"type": "error", "message": f"I didn't understand that query. Try: 'how many records', 'find invalid emails', 'show distribution of industry', 'top 10 by score'"}


def get_query_suggestions(df: pd.DataFrame) -> list[str]:
    """Generate query suggestions based on available columns."""
    suggestions = [
        "How many records?",
        "Find invalid emails",
        "Show duplicates",
    ]

    if "industry" in [c.lower() for c in df.columns]:
        suggestions.append("Distribution of industry")
    if "email_category" in df.columns:
        suggestions.append("How many records with email_category is valid?")
    if "icp_score" in df.columns:
        suggestions.append("Top 10 by icp_score")
    if "is_stale" in df.columns:
        suggestions.append("Find stale records")
    if any("score" in c.lower() for c in df.columns):
        suggestions.append("Average of score")

    return suggestions
