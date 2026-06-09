"""Account-level scoring — aggregate signals across all contacts in an account."""

from __future__ import annotations

from datetime import datetime

import pandas as pd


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

    def score_accounts(self, df: pd.DataFrame) -> pd.DataFrame:
        """Score accounts by aggregating contact-level data.

        Groups by company/domain and computes account-level scores.
        """
        df = df.copy()

        # Find grouping column (company or domain)
        group_col = self._find_col(df, "company") or self._find_col(df, "domain")
        if not group_col:
            df["account_score"] = 50.0
            return df

        # Find score column
        score_col = self._find_score_col(df)

        # Compute per-account metrics
        account_metrics = {}

        for group_name, group_df in df.groupby(group_col):
            if pd.isna(group_name) or str(group_name).strip() == "":
                continue

            metrics = {
                "contact_count": len(group_df),
                "avg_score": 50.0,
                "max_score": 50.0,
                "seniority_score": self._compute_seniority_score(group_df),
                "completeness": self._compute_group_completeness(group_df),
                "engagement": self._compute_engagement_score(group_df),
            }

            if score_col:
                scores = pd.to_numeric(group_df[score_col], errors="coerce").dropna()
                if len(scores) > 0:
                    metrics["avg_score"] = float(scores.mean())
                    metrics["max_score"] = float(scores.max())

            # Composite account score
            score = (
                min(metrics["contact_count"] / 5, 1.0) * 100 * self.scoring_config["contact_count_weight"] +
                metrics["avg_score"] * self.scoring_config["avg_score_weight"] +
                metrics["max_score"] * self.scoring_config["max_score_weight"] +
                metrics["seniority_score"] * self.scoring_config["seniority_weight"] +
                metrics["completeness"] * 100 * self.scoring_config["completeness_weight"] +
                metrics["engagement"] * self.scoring_config["engagement_weight"]
            )

            account_metrics[str(group_name)] = {
                **metrics,
                "account_score": round(score, 1),
            }

        # Map account scores back to contacts
        df["account_score"] = df[group_col].map(
            lambda x: account_metrics.get(str(x), {}).get("account_score", 50.0)
        )
        df["account_contact_count"] = df[group_col].map(
            lambda x: account_metrics.get(str(x), {}).get("contact_count", 1)
        )

        # Assign tiers
        df["account_tier"] = pd.cut(
            df["account_score"],
            bins=[-1, 25, 50, 75, 101],
            labels=["D", "C", "B", "A"]
        )

        return df

    def get_account_summary(self, df: pd.DataFrame) -> dict:
        """Get account-level summary after scoring."""
        if "account_score" not in df.columns:
            df = self.score_accounts(df)

        group_col = self._find_col(df, "company") or self._find_col(df, "domain")
        if not group_col:
            return {"error": "No grouping column found"}

        accounts = df.groupby(group_col).agg(
            contacts=pd.NamedAgg(column=group_col, aggfunc="count"),
            account_score=pd.NamedAgg(column="account_score", aggfunc="first"),
        ).sort_values("account_score", ascending=False)

        return {
            "total_accounts": len(accounts),
            "tier_distribution": df["account_tier"].value_counts().to_dict() if "account_tier" in df.columns else {},
            "top_accounts": accounts.head(10).reset_index().to_dict(orient="records"),
            "avg_account_score": round(float(accounts["account_score"].mean()), 1),
            "avg_contacts_per_account": round(float(accounts["contacts"].mean()), 1),
        }

    def _compute_seniority_score(self, group_df: pd.DataFrame) -> float:
        """Score based on seniority of contacts in the account."""
        title_col = self._find_col(group_df, "title")
        if not title_col:
            return 50.0

        senior_keywords = {"ceo", "cfo", "cto", "coo", "vp", "vice president",
                          "director", "head of", "chief", "svp", "evp", "president"}

        titles = group_df[title_col].dropna().astype(str).str.lower()
        senior_count = sum(1 for t in titles if any(k in t for k in senior_keywords))

        if len(titles) == 0:
            return 50.0

        # Having senior contacts is a strong signal
        return min(senior_count / max(len(titles) * 0.3, 1), 1.0) * 100

    def _compute_group_completeness(self, group_df: pd.DataFrame) -> float:
        """Compute data completeness for the account group."""
        if len(group_df) == 0:
            return 0.0
        total_cells = len(group_df) * len(group_df.columns)
        filled = total_cells - int(group_df.isna().sum().sum())
        return filled / total_cells if total_cells > 0 else 0.0

    def _compute_engagement_score(self, group_df: pd.DataFrame) -> float:
        """Compute engagement score from available engagement columns."""
        engagement_cols = [c for c in group_df.columns
                         if any(k in c.lower() for k in ["activity", "engagement", "visit", "open", "click"])]
        if not engagement_cols:
            return 50.0

        scores = []
        for col in engagement_cols:
            values = pd.to_numeric(group_df[col], errors="coerce").dropna()
            if len(values) > 0:
                scores.append(min(float(values.mean()) / 100 * 100, 100))

        return sum(scores) / len(scores) if scores else 50.0

    def _find_col(self, df: pd.DataFrame, keyword: str) -> str | None:
        for col in df.columns:
            if keyword in col.lower():
                return col
        return None

    def _find_score_col(self, df: pd.DataFrame) -> str | None:
        for col in df.columns:
            if "icp_score" in col.lower():
                return col
        for col in df.columns:
            if "score" in col.lower() and "account" not in col.lower():
                return col
        return None
