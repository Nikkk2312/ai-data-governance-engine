"""Audience/segment auto-population from scores — build dynamic audiences."""

from __future__ import annotations

from datetime import datetime

import pandas as pd


class AudienceDefinition:
    """A dynamic audience definition with criteria."""

    def __init__(self, name: str, description: str = ""):
        self.id = f"aud_{hash(name) % 100000:05d}"
        self.name = name
        self.description = description
        self.criteria: list[dict] = []
        self.created_at = datetime.now().isoformat()
        self.last_evaluated: str | None = None
        self.member_count: int = 0

    def add_criterion(self, field: str, operator: str, value):
        """Add a criterion: field operator value."""
        self.criteria.append({"field": field, "operator": operator, "value": value})

    def evaluate(self, df: pd.DataFrame) -> pd.Series:
        """Evaluate which records belong to this audience."""
        mask = pd.Series(True, index=df.index)

        for criterion in self.criteria:
            field = criterion["field"]
            op = criterion["operator"]
            value = criterion["value"]

            col = self._find_col(df, field)
            if not col:
                continue

            series = df[col]

            if op == ">=":
                numeric = pd.to_numeric(series, errors="coerce")
                mask &= numeric >= float(value)
            elif op == "<=":
                numeric = pd.to_numeric(series, errors="coerce")
                mask &= numeric <= float(value)
            elif op == ">":
                numeric = pd.to_numeric(series, errors="coerce")
                mask &= numeric > float(value)
            elif op == "<":
                numeric = pd.to_numeric(series, errors="coerce")
                mask &= numeric < float(value)
            elif op == "==":
                mask &= series.astype(str).str.lower().str.strip() == str(value).lower().strip()
            elif op == "!=":
                mask &= series.astype(str).str.lower().str.strip() != str(value).lower().strip()
            elif op == "contains":
                mask &= series.astype(str).str.lower().str.contains(str(value).lower(), na=False)
            elif op == "not_contains":
                mask &= ~series.astype(str).str.lower().str.contains(str(value).lower(), na=False)
            elif op == "in":
                values_list = [str(v).lower().strip() for v in value] if isinstance(value, list) else [str(value).lower()]
                mask &= series.astype(str).str.lower().str.strip().isin(values_list)
            elif op == "not_empty":
                mask &= series.notna() & (series.astype(str).str.strip() != "")
            elif op == "is_empty":
                mask &= series.isna() | (series.astype(str).str.strip() == "")

        self.last_evaluated = datetime.now().isoformat()
        self.member_count = int(mask.sum())
        return mask

    def _find_col(self, df: pd.DataFrame, field: str) -> str | None:
        if field in df.columns:
            return field
        for col in df.columns:
            if field in col.lower():
                return col
        return None

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "criteria": self.criteria,
            "member_count": self.member_count,
            "last_evaluated": self.last_evaluated,
            "created_at": self.created_at,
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
        a = AudienceDefinition("low_score_leads", "Leads scoring below 30")
        a.add_criterion("icp_score", "<=", 30)
        self.audiences[a.id] = a

        # Enterprise accounts
        a = AudienceDefinition("enterprise", "Large companies (500+ employees)")
        a.add_criterion("employee", ">=", 500)
        self.audiences[a.id] = a

        # Incomplete records
        a = AudienceDefinition("incomplete_data", "Records missing key fields")
        a.add_criterion("email", "not_empty", True)
        a.add_criterion("company", "is_empty", True)
        self.audiences[a.id] = a

    def create_audience(self, name: str, description: str = "",
                        criteria: list[dict] = None) -> AudienceDefinition:
        """Create a new audience."""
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
            results[audience.name] = {
                "members": int(mask.sum()),
                "percentage": round(float(mask.mean()) * 100, 1),
            }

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
        overlap = (mask_a & mask_b).sum()

        return {
            "audience_a": a.name,
            "audience_b": b.name,
            "members_a": int(mask_a.sum()),
            "members_b": int(mask_b.sum()),
            "overlap": int(overlap),
            "overlap_rate": round(overlap / min(mask_a.sum(), mask_b.sum()), 3) if min(mask_a.sum(), mask_b.sum()) > 0 else 0,
        }

    def get_stats(self) -> dict:
        return {
            "total_audiences": len(self.audiences),
            "audiences": {a.name: a.member_count for a in self.audiences.values()},
        }
