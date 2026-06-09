"""Buying signals engine — detect and score signals from data patterns."""

from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd


class SignalDefinition:
    """A custom signal definition."""

    def __init__(self, name: str, signal_type: str, config: dict, weight: float = 1.0):
        self.name = name
        self.signal_type = signal_type  # field_threshold, pattern_match, recency, composite
        self.config = config
        self.weight = weight

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "type": self.signal_type,
            "config": self.config,
            "weight": self.weight,
        }


class SignalEngine:
    """Detects buying signals from data patterns."""

    def __init__(self):
        self.signals: list[SignalDefinition] = []
        self._init_default_signals()

    def _init_default_signals(self):
        """Register built-in signal definitions."""
        self.signals = [
            SignalDefinition("hiring_signal", "pattern_match", {
                "field": "title",
                "patterns": ["head of", "vp", "director", "hiring"],
                "description": "Company is hiring leadership roles",
            }, weight=3.0),
            SignalDefinition("high_employee_growth", "field_threshold", {
                "field": "employee_count",
                "operator": "greater_than",
                "value": 100,
                "description": "Company has significant headcount",
            }, weight=2.0),
            SignalDefinition("recent_activity", "recency", {
                "field": "last_activity_date",
                "max_days": 30,
                "description": "Recent engagement activity",
            }, weight=2.5),
            SignalDefinition("technology_match", "pattern_match", {
                "field": "technologies",
                "patterns": ["salesforce", "hubspot", "marketo", "outreach"],
                "description": "Uses complementary tech stack",
            }, weight=2.0),
            SignalDefinition("enterprise_size", "field_threshold", {
                "field": "employee_count",
                "operator": "greater_than",
                "value": 1000,
                "description": "Enterprise-size company",
            }, weight=1.5),
            SignalDefinition("icp_fit", "field_threshold", {
                "field": "icp_score",
                "operator": "greater_than",
                "value": 70,
                "description": "High ICP fit score",
            }, weight=3.0),
        ]

    def add_signal(self, name: str, signal_type: str, config: dict,
                   weight: float = 1.0) -> SignalDefinition:
        signal = SignalDefinition(name, signal_type, config, weight)
        self.signals.append(signal)
        return signal

    def detect_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Detect all signals and add signal columns to DataFrame."""
        df = df.copy()
        signal_cols = []

        for signal in self.signals:
            col_name = f"signal_{signal.name}"
            df[col_name] = self._evaluate_signal(df, signal)
            signal_cols.append(col_name)

        # Compute composite signal score
        if signal_cols:
            scores = pd.DataFrame(index=df.index)
            for i, signal in enumerate(self.signals):
                col_name = signal_cols[i]
                scores[col_name] = df[col_name].astype(float) * signal.weight

            df["signal_score"] = scores.sum(axis=1).round(1)
            max_possible = sum(s.weight for s in self.signals)
            df["signal_strength"] = (df["signal_score"] / max_possible * 100).round(1) if max_possible > 0 else 0

            # Tier assignment
            df["signal_tier"] = pd.cut(
                df["signal_strength"],
                bins=[-1, 25, 50, 75, 101],
                labels=["cold", "warm", "hot", "on_fire"]
            )

        return df

    def _evaluate_signal(self, df: pd.DataFrame, signal: SignalDefinition) -> pd.Series:
        """Evaluate a single signal against the DataFrame."""
        config = signal.config
        field = config.get("field", "")

        if field not in df.columns:
            return pd.Series(0, index=df.index)

        if signal.signal_type == "field_threshold":
            operator = config.get("operator", "greater_than")
            value = config.get("value", 0)
            numeric = pd.to_numeric(df[field], errors="coerce")

            if operator == "greater_than":
                return (numeric > float(value)).astype(int)
            elif operator == "less_than":
                return (numeric < float(value)).astype(int)
            elif operator == "equals":
                return (df[field].astype(str) == str(value)).astype(int)

        elif signal.signal_type == "pattern_match":
            patterns = config.get("patterns", [])
            if not patterns:
                return pd.Series(0, index=df.index)
            pattern_regex = "|".join(patterns)
            return df[field].astype(str).str.contains(
                pattern_regex, case=False, na=False
            ).astype(int)

        elif signal.signal_type == "recency":
            max_days = config.get("max_days", 30)
            dates = pd.to_datetime(df[field], errors="coerce")
            cutoff = pd.Timestamp.now() - timedelta(days=max_days)
            return (dates >= cutoff).fillna(False).astype(int)

        elif signal.signal_type == "composite":
            sub_signals = config.get("signals", [])
            composite = pd.Series(0, index=df.index)
            for sub_name in sub_signals:
                sub = next((s for s in self.signals if s.name == sub_name), None)
                if sub:
                    composite += self._evaluate_signal(df, sub)
            return (composite > 0).astype(int)

        return pd.Series(0, index=df.index)

    def get_signal_summary(self, df: pd.DataFrame) -> dict:
        """Get summary of signal detection results."""
        signal_cols = [c for c in df.columns if c.startswith("signal_") and c not in
                       ("signal_score", "signal_strength", "signal_tier")]

        summary = {}
        for col in signal_cols:
            name = col.replace("signal_", "")
            summary[name] = {
                "detected": int(df[col].sum()) if col in df.columns else 0,
                "rate": round(float(df[col].mean()), 3) if col in df.columns else 0,
            }

        tier_dist = {}
        if "signal_tier" in df.columns:
            tier_dist = df["signal_tier"].value_counts().to_dict()

        return {
            "total_records": len(df),
            "signals_evaluated": len(self.signals),
            "signal_breakdown": summary,
            "tier_distribution": {str(k): v for k, v in tier_dist.items()},
            "avg_signal_score": round(float(df["signal_score"].mean()), 1) if "signal_score" in df.columns else 0,
        }

    def list_signals(self) -> list[dict]:
        return [s.to_dict() for s in self.signals]
