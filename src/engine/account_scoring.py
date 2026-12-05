"""Account-level scoring: combine signals across all contacts of one company.

The account score (0 to 100) is a weighted mix of the signals that are really
in the data: how many contacts, their scores, how senior they are, how complete
their records are, and engagement columns. A signal that is not in the data is
left out and the other weights are scaled up. No neutral filler value is used.
Rows with no company get no account score.
"""

from __future__ import annotations

import re

import pandas as pd

from engine import columns as cols
from engine.title_standardization import classify_title

# Columns this module adds. They never count as input on a second run.
OUTPUT_COLUMNS = ("account_score", "account_contact_count", "account_tier")

_DOMAIN_COLUMNS = ("domain", "company_domain", "email_domain", "website_domain")
_SENIOR_LEVELS = {"c_level", "vp", "director"}


def _account_key(value) -> str:
    """One spelling per account: "Northwind Demo " and "northwind demo" are the same."""
    return re.sub(r"\s+", " ", cols.text(value)).lower()


class AccountScorer:
    """Scores accounts (companies) by aggregating signals from all associated contacts."""

    def __init__(self):
        self.scoring_config = {
            "contact_count_weight": 0.15,
            "avg_score_weight": 0.30,
            "max_score_weight": 0.20,
            "seniority_weight": 0.15,
            "completeness_weight": 0.10,
            "engagement_weight": 0.10,
        }
        self.last_signals_used: list[str] = []

    def score_accounts(self, df: pd.DataFrame) -> pd.DataFrame:
        """Score accounts by aggregating contact-level data.

        Groups by company (or domain when there is no company column) and adds
        ``account_score``, ``account_contact_count`` and ``account_tier``.
        Safe to run more than once: its own columns are never read as input.
        """
        df = df.copy()

        group_col = self._group_column(df)
        if not group_col:
            df["account_score"] = float("nan")
            df["account_contact_count"] = float("nan")
            df["account_tier"] = None
            df.attrs["account_scoring_error"] = "No company or domain column found"
            self.last_signals_used = []
            return df
        df.attrs.pop("account_scoring_error", None)

        keys = df[group_col].map(_account_key)
        score_col = self._find_score_col(df)
        title_col = cols.title_column(df)
        row_completeness = self._row_completeness(df)
        engagement_cols = self._engagement_columns(df)

        scores = None
        if score_col:
            raw = pd.to_numeric(df[score_col], errors="coerce")
            # icp_score is stored as a fraction (0 to 1): read it as 0 to 100
            scores = raw.map(cols.as_percent).astype(float) if "icp_score" in str(score_col).lower() else raw

        account_scores: dict[str, float] = {}
        account_counts: dict[str, int] = {}
        signals_used: set[str] = set()

        # Positions, not labels: the index may have gaps or repeats after filtering.
        for key, positions in df.groupby(keys.to_numpy()).indices.items():
            if not key:
                continue
            group_df = df.iloc[positions]

            signals: dict[str, float] = {
                "contact_count": min(len(group_df) / 5, 1.0) * 100,
                "completeness": float(row_completeness.iloc[positions].mean()) * 100,
            }
            if scores is not None:
                group_scores = scores.iloc[positions].dropna()
                if len(group_scores) > 0:
                    signals["avg_score"] = float(group_scores.mean())
                    signals["max_score"] = float(group_scores.max())
            if title_col:
                seniority = self._compute_seniority_score(group_df)
                if seniority is not None:
                    signals["seniority"] = seniority
            engagement = self._compute_engagement_score(group_df, engagement_cols)
            if engagement is not None:
                signals["engagement"] = engagement

            weight_sum = sum(self.scoring_config[f"{name}_weight"] for name in signals)
            score = sum(value * self.scoring_config[f"{name}_weight"] for name, value in signals.items())
            account_scores[key] = round(min(max(score / weight_sum, 0.0), 100.0), 1) if weight_sum > 0 else float("nan")
            account_counts[key] = len(group_df)
            signals_used.update(signals)

        self.last_signals_used = sorted(signals_used)

        # Map account scores back to contacts. A row with no company stays empty.
        df["account_score"] = keys.map(account_scores).astype(float)
        df["account_contact_count"] = keys.map(account_counts).astype(float)

        # Assign tiers
        df["account_tier"] = pd.cut(
            df["account_score"],
            bins=[-1, 25, 50, 75, 101],
            labels=["D", "C", "B", "A"]
        )

        return df

    def get_account_summary(self, df: pd.DataFrame) -> dict:
        """Get account-level summary after scoring.

        ``tier_distribution`` counts accounts. ``contact_tier_distribution``
        counts the contacts inside them.
        """
        if "account_score" not in df.columns:
            df = self.score_accounts(df)

        group_col = self._group_column(df)
        if not group_col:
            return {"error": "No grouping column found"}

        keys = df[group_col].map(_account_key)
        has_account = (keys != "").to_numpy()
        scored = df[has_account]
        scored_keys = keys.to_numpy()[has_account]

        accounts = pd.DataFrame({
            group_col: scored.groupby(scored_keys)[group_col].first().map(cols.text),
            "contacts": scored.groupby(scored_keys)[group_col].size(),
            "account_score": scored.groupby(scored_keys)["account_score"].first(),
        }).sort_values("account_score", ascending=False)

        if "account_tier" in df.columns and len(accounts):
            account_tiers = scored.groupby(scored_keys, observed=True)["account_tier"].first()
            tier_distribution = {str(k): int(v) for k, v in account_tiers.value_counts().items()}
            contact_tiers = {str(k): int(v) for k, v in scored["account_tier"].value_counts().items()}
        else:
            tier_distribution, contact_tiers = {}, {}

        top = [
            {group_col: row[group_col], "contacts": int(row["contacts"]),
             "account_score": None if pd.isna(row["account_score"]) else float(row["account_score"])}
            for _, row in accounts.head(10).iterrows()
        ]
        has_scores = len(accounts) > 0 and accounts["account_score"].notna().any()

        return {
            "total_accounts": len(accounts),
            "tier_distribution": tier_distribution,
            "contact_tier_distribution": contact_tiers,
            "top_accounts": top,
            "avg_account_score": round(float(accounts["account_score"].mean()), 1) if has_scores else 0.0,
            "avg_contacts_per_account": round(float(accounts["contacts"].mean()), 1) if len(accounts) else 0.0,
            "contacts_without_account": int((keys == "").sum()),
            "signals_used": list(self.last_signals_used),
        }

    def _compute_seniority_score(self, group_df: pd.DataFrame) -> float | None:
        """Score based on seniority of contacts in the account (0 to 100).

        A contact is senior when the title reads as director, VP or C-level on
        whole words. Returns None when there is no title to read.
        """
        title_col = cols.title_column(group_df)
        if not title_col:
            return None

        titles = [cols.text(t) for t in group_df[title_col] if cols.is_filled(t)]
        if not titles:
            return None

        senior_count = sum(1 for t in titles if classify_title(t).get("seniority") in _SENIOR_LEVELS)

        # Having senior contacts is a strong signal
        return min(senior_count / max(len(titles) * 0.3, 1), 1.0) * 100

    def _input_columns(self, df: pd.DataFrame) -> list:
        """Columns that came with the data: not derived, not this module's own output."""
        return [c for c in df.columns if c not in OUTPUT_COLUMNS and not cols.is_derived(c)]

    def _row_completeness(self, df: pd.DataFrame) -> pd.Series:
        """Share of filled input cells per row (0 to 1). Blank text counts as empty."""
        input_cols = self._input_columns(df)
        if not input_cols:
            return pd.Series(0.0, index=df.index)
        filled = df[input_cols].apply(lambda s: s.map(cols.is_filled))
        return filled.mean(axis=1).astype(float)

    def _compute_group_completeness(self, group_df: pd.DataFrame) -> float:
        """Compute data completeness for the account group (0 to 1)."""
        if len(group_df) == 0:
            return 0.0
        return float(self._row_completeness(group_df).mean())

    def _engagement_columns(self, df: pd.DataFrame) -> list:
        return [c for c in self._input_columns(df)
                if any(k in str(c).lower() for k in ["activity", "engagement", "visit", "open", "click"])
                and pd.to_numeric(df[c], errors="coerce").notna().any()]

    def _compute_engagement_score(self, group_df: pd.DataFrame, engagement_cols: list = None) -> float | None:
        """Mean of the numeric engagement columns, capped at 0 to 100. None when there are none."""
        if engagement_cols is None:
            engagement_cols = self._engagement_columns(group_df)
        scores = []
        for col in engagement_cols:
            values = pd.to_numeric(group_df[col], errors="coerce").dropna()
            if len(values) > 0:
                scores.append(min(max(float(values.mean()), 0.0), 100.0))

        return sum(scores) / len(scores) if scores else None

    def _group_column(self, df: pd.DataFrame) -> str | None:
        """The company column, or a domain column when there is no company."""
        return self._find_col(df, "company") or self._find_col(df, "domain")

    def _find_col(self, df: pd.DataFrame, keyword: str) -> str | None:
        """Find the raw column for "company", "domain" or "title" (exact names only)."""
        if keyword == "company":
            found = cols.company_columns(df)
            return found[0] if found else None
        if keyword == "domain":
            by_name = {str(c).lower(): c for c in reversed(list(df.columns))}
            for name in _DOMAIN_COLUMNS:
                if name in by_name:
                    return by_name[name]
            found = cols.website_columns(df)
            return found[0] if found else None
        if keyword == "title":
            return cols.title_column(df)
        by_name = {str(c).lower(): c for c in reversed(list(df.columns))}
        return by_name.get(keyword.lower())

    def _find_score_col(self, df: pd.DataFrame) -> str | None:
        for col in df.columns:
            if "icp_score" in str(col).lower():
                return col
        for col in df.columns:
            lower = str(col).lower()
            if "score" in lower and "account" not in lower and pd.to_numeric(df[col], errors="coerce").notna().any():
                return col
        return None
