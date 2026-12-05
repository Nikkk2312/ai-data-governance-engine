"""Audiences (segments) built from rules on score and attribute columns.

A criterion that cannot be applied (the column is not in the data, the
operator is unknown, or a number is needed and none was given) matches no
record. The reason is kept in ``AudienceDefinition.last_errors`` and shown in
the ``evaluate_all`` report, so an audience is never filled by accident.
"""

from __future__ import annotations

import hashlib
import math
from datetime import datetime

import pandas as pd

from engine import columns as cols

OPERATORS = (">=", "<=", ">", "<", "==", "!=", "contains", "not_contains", "in", "not_empty", "is_empty")

# Short field names used by the default audiences, and the columns they may point at.
_EMPLOYEE_COLUMNS = (
    "employees", "employee_count", "employeecount", "num_employees", "number_of_employees",
    "no_of_employees", "headcount", "company_size",
)


def _key(name) -> str:
    return str(name).strip().lower().replace(" ", "_").replace("-", "_")


def _plain(value) -> str:
    """Text for one cell. Whole floats lose the trailing ".0"."""
    if isinstance(value, float) and math.isfinite(value) and value == int(value):
        return str(int(value))
    return str(value)


def _as_text(series: pd.Series) -> pd.Series:
    """Cells as lower-case stripped text. Missing cells become "", never "nan"."""
    out = series.astype(object).where(series.notna(), "")
    return out.map(lambda v: _plain(v).strip().lower())


class AudienceDefinition:
    """A dynamic audience definition with criteria."""

    def __init__(self, name: str, description: str = ""):
        # A digest of the name: the same audience keeps its id across restarts.
        self.id = "aud_" + hashlib.sha1(str(name).encode("utf-8")).hexdigest()[:10]
        self.name = name
        self.description = description
        self.criteria: list[dict] = []
        self.created_at = datetime.now().isoformat()
        self.last_evaluated: str | None = None
        self.member_count: int = 0
        self.last_errors: list[str] = []

    def add_criterion(self, field: str, operator: str, value):
        """Add a criterion: field operator value."""
        self.criteria.append({"field": field, "operator": operator, "value": value})

    def evaluate(self, df: pd.DataFrame) -> pd.Series:
        """Evaluate which records belong to this audience.

        Every criterion must hold. A criterion that cannot be applied matches
        nothing and its reason is added to ``last_errors``.
        """
        mask = pd.Series(True, index=df.index)
        errors: list[str] = []

        for criterion in self.criteria:
            field = criterion["field"]
            op = criterion["operator"]
            value = criterion["value"]

            if op not in OPERATORS:
                errors.append(f"Unknown operator '{op}' on field '{field}'")
                mask &= False
                continue

            col = self._find_col(df, field)
            if not col:
                errors.append(f"No column found for field '{field}'")
                mask &= False
                continue

            series = df[col]
            filled = series.notna()

            if op in (">=", "<=", ">", "<"):
                try:
                    limit = float(value)
                except (TypeError, ValueError):
                    errors.append(f"Operator '{op}' on field '{field}' needs a number, got {value!r}")
                    mask &= False
                    continue
                numeric = pd.to_numeric(series, errors="coerce")
                if _key(col) == "icp_score":
                    # icp_score is stored as a fraction (0 to 1). Read both sides
                    # as 0 to 100 so "icp_score >= 75" and ">= 0.75" mean the same.
                    numeric = numeric.map(cols.as_percent).astype(float)
                    limit = cols.as_percent(limit)
                if op == ">=":
                    hit = numeric >= limit
                elif op == "<=":
                    hit = numeric <= limit
                elif op == ">":
                    hit = numeric > limit
                else:
                    hit = numeric < limit
                mask &= hit.fillna(False)
                continue

            cells = _as_text(series)
            if op in ("==", "!="):
                same = filled & (cells == _plain(value).lower().strip())
                try:
                    # "75", 75 and 75.0 are the same number
                    same = same | (pd.to_numeric(series, errors="coerce") == float(value)).fillna(False)
                except (TypeError, ValueError):
                    pass
                mask &= same if op == "==" else ~same
            elif op == "contains":
                mask &= filled & cells.str.contains(_plain(value).lower(), regex=False)
            elif op == "not_contains":
                mask &= ~(filled & cells.str.contains(_plain(value).lower(), regex=False))
            elif op == "in":
                wanted = value if isinstance(value, (list, tuple, set)) else [value]
                mask &= filled & cells.isin([_plain(v).lower().strip() for v in wanted])
            elif op == "not_empty":
                mask &= filled & (cells != "")
            elif op == "is_empty":
                mask &= ~filled | (cells == "")

        self.last_errors = errors
        self.last_evaluated = datetime.now().isoformat()
        self.member_count = int(mask.sum())
        return mask

    def _find_col(self, df: pd.DataFrame, field: str) -> str | None:
        """Resolve a criterion field to a column.

        An exact name wins. Then the known short names ("email", "company",
        "employee", "phone", "title", "country") are resolved to the raw data
        column, never to a column the engine added such as "email_category".
        """
        if field in df.columns:
            return field
        wanted = _key(field)
        if not wanted:
            return None
        by_key = {_key(c): c for c in reversed(list(df.columns))}
        if wanted in by_key:
            return by_key[wanted]

        if wanted in ("email", "email_address"):
            found = cols.email_columns(df)
        elif wanted in ("company", "company_name", "account"):
            found = cols.company_columns(df)
        elif wanted in ("phone", "phone_number", "mobile"):
            found = cols.phone_columns(df)
        elif wanted in ("title", "job_title"):
            title = cols.title_column(df)
            found = [title] if title else []
        elif wanted == "country":
            found = cols.country_columns(df)
        elif wanted in ("employee", "employees", "employee_count"):
            found = [by_key[name] for name in _EMPLOYEE_COLUMNS if name in by_key]
        else:
            found = []
        return found[0] if found else None

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "criteria": self.criteria,
            "member_count": self.member_count,
            "last_evaluated": self.last_evaluated,
            "created_at": self.created_at,
            "last_errors": self.last_errors,
        }


class AudienceManager:
    """Manages dynamic audiences based on scores and attributes."""

    def __init__(self):
        self.audiences: dict[str, AudienceDefinition] = {}
        self._load_defaults()

    def _load_defaults(self):
        """Load default score-based audiences."""
        # High-value prospects
        a = AudienceDefinition("high_value_prospects", "Leads with ICP score >= 75")
        a.add_criterion("icp_score", ">=", 75)
        self.audiences[a.id] = a

        # At-risk (low score, has been contacted)
        a = AudienceDefinition("low_score_leads", "Leads scoring 30 or below")
        a.add_criterion("icp_score", "<=", 30)
        self.audiences[a.id] = a

        # Enterprise accounts
        a = AudienceDefinition("enterprise", "Large companies (500+ employees)")
        a.add_criterion("employee", ">=", 500)
        self.audiences[a.id] = a

        # Incomplete records
        a = AudienceDefinition("incomplete_data", "Records with an email but no company")
        a.add_criterion("email", "not_empty", True)
        a.add_criterion("company", "is_empty", True)
        self.audiences[a.id] = a

    def create_audience(self, name: str, description: str = "",
                        criteria: list[dict] = None) -> AudienceDefinition:
        """Create a new audience. An audience with the same name is replaced."""
        audience = AudienceDefinition(name, description)
        if criteria:
            for c in criteria:
                audience.add_criterion(c.get("field", ""), c.get("operator", ">="), c.get("value", 0))
        self.audiences[audience.id] = audience
        return audience

    def evaluate_all(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        """Evaluate all audiences and tag records."""
        df = df.copy()
        results = {}

        for audience in self.audiences.values():
            mask = audience.evaluate(df)
            col_name = f"audience_{audience.name}"
            df[col_name] = mask
            entry = {
                "members": int(mask.sum()),
                "percentage": round(float(mask.mean()) * 100, 1) if len(mask) else 0.0,
            }
            if audience.last_errors:
                entry["errors"] = list(audience.last_errors)
            results[audience.name] = entry

        report = {
            "audiences_evaluated": len(self.audiences),
            "results": results,
            "total_records": len(df),
        }

        return df, report

    def get_audience_members(self, audience_id: str, df: pd.DataFrame) -> pd.DataFrame:
        """Get members of a specific audience."""
        audience = self.audiences.get(audience_id)
        if not audience:
            return df.head(0)

        mask = audience.evaluate(df)
        return df[mask]

    def list_audiences(self) -> list[dict]:
        return [a.to_dict() for a in self.audiences.values()]

    def get_overlap(self, df: pd.DataFrame, audience_a_id: str, audience_b_id: str) -> dict:
        """Calculate overlap between two audiences."""
        a = self.audiences.get(audience_a_id)
        b = self.audiences.get(audience_b_id)
        if not a or not b:
            return {"error": "Audience not found"}

        mask_a = a.evaluate(df)
        mask_b = b.evaluate(df)
        overlap = int((mask_a & mask_b).sum())
        smaller = int(min(mask_a.sum(), mask_b.sum()))

        return {
            "audience_a": a.name,
            "audience_b": b.name,
            "members_a": int(mask_a.sum()),
            "members_b": int(mask_b.sum()),
            "overlap": overlap,
            "overlap_rate": round(overlap / smaller, 3) if smaller > 0 else 0,
        }

    def get_stats(self) -> dict:
        return {
            "total_audiences": len(self.audiences),
            "audiences": {a.name: a.member_count for a in self.audiences.values()},
        }
