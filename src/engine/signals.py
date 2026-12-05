"""Signals engine: flag records from patterns in the data that is already there.

Every signal is a rule over the columns of the dataset (a threshold, a keyword,
a recent date). Nothing is fetched from outside, so a signal can only be as
good as the column it reads.
"""

from __future__ import annotations

import re
from datetime import timedelta

import pandas as pd

from engine.columns import as_percent, is_filled, parse_dates, text
from engine.title_standardization import has_keyword

# Score columns stored as a fraction from 0 to 1. Thresholds for them may be
# given either way (0.7 or 70): both sides are read as 0 to 100.
FRACTION_SCORE_FIELDS = {"icp_score"}

_HAS_TIMEZONE = re.compile(r"(?:Z|[+-]\d{2}:?\d{2})$")


def _key(value) -> str:
    """A value as text for comparison: lower case, "5.0" reads as "5", missing reads as ""."""
    if not is_filled(value):
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return text(value).lower()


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
    """Detects signals from data patterns."""

    def __init__(self):
        self.signals: list[SignalDefinition] = []
        self._init_default_signals()

    def _init_default_signals(self):
        """Register built-in signal definitions."""
        self.signals = [
            SignalDefinition("hiring_signal", "pattern_match", {
                "field": "title",
                "patterns": ["head of", "vp", "director", "hiring"],
                "description": "Contact's own title holds a leadership or hiring keyword (not a feed of open roles)",
            }, weight=3.0),
            SignalDefinition("high_employee_growth", "field_threshold", {
                "field": "employee_count",
                "operator": "greater_than",
                "value": 100,
                "description": "Headcount above 100 (a size check, not growth over time)",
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
                "description": "High ICP fit score (above 70 out of 100)",
            }, weight=3.0),
        ]

    def add_signal(self, name: str, signal_type: str, config: dict,
                   weight: float = 1.0) -> SignalDefinition:
        """Add a signal. A signal with the same name is replaced, not added a second time."""
        signal = SignalDefinition(name, signal_type, config or {}, weight)
        for position, existing in enumerate(self.signals):
            if existing.name == name:
                self.signals[position] = signal
                return signal
        self.signals.append(signal)
        return signal

    def detect_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Detect all signals and add signal columns to DataFrame."""
        df = df.copy()
        signal_cols = []

        for signal in self.signals:
            col_name = f"signal_{signal.name}"
            df[col_name] = self._evaluate_signal(df, signal).astype(int)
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

    def _field(self, df: pd.DataFrame, field):
        """The column for a configured field: the exact name, then the same name in another case."""
        if field in df.columns:
            return field
        wanted = str(field).lower()
        for col in df.columns:
            if str(col).lower() == wanted:
                return col
        return None

    def _evaluate_signal(self, df: pd.DataFrame, signal: SignalDefinition, _seen: tuple = ()) -> pd.Series:
        """Evaluate a single signal against the DataFrame. Returns 1 where it fires, else 0."""
        config = signal.config or {}
        zeros = pd.Series(0, index=df.index, dtype=int)

        if signal.signal_type == "composite":
            # Fires when any of the named signals fires. It reads no field of its own.
            composite = zeros.copy()
            for sub_name in config.get("signals", []):
                sub = next((s for s in self.signals if s.name == sub_name), None)
                if sub is not None and sub is not signal and sub.name not in _seen:
                    composite = composite + self._evaluate_signal(df, sub, _seen + (signal.name,))
            return (composite > 0).astype(int)

        field = self._field(df, config.get("field", ""))
        if field is None:
            return zeros

        if signal.signal_type == "field_threshold":
            operator = config.get("operator", "greater_than")
            value = config.get("value", 0)

            if operator == "equals":
                wanted = _key(value)
                return df[field].map(lambda v: is_filled(v) and _key(v) == wanted).astype(int)

            numeric = pd.to_numeric(df[field], errors="coerce")
            try:
                threshold = float(value)
            except (TypeError, ValueError):
                return zeros
            if str(field).lower() in FRACTION_SCORE_FIELDS:
                numeric = numeric.map(as_percent).astype(float)
                threshold = as_percent(threshold)

            # A missing value is NaN here, and NaN never passes a comparison
            if operator == "greater_than":
                return (numeric > threshold).astype(int)
            elif operator == "less_than":
                return (numeric < threshold).astype(int)
            elif operator in ("greater_or_equal", "at_least"):
                return (numeric >= threshold).astype(int)
            elif operator in ("less_or_equal", "at_most"):
                return (numeric <= threshold).astype(int)

        elif signal.signal_type == "pattern_match":
            patterns = [text(p) for p in config.get("patterns", []) if is_filled(p)]
            if not patterns:
                return zeros
            values = df[field].map(text)
            if config.get("regex"):
                # Patterns are regular expressions only when the config says so
                try:
                    compiled = re.compile("|".join(patterns), re.IGNORECASE)
                except re.error:
                    return zeros
                return values.map(lambda v: bool(v) and bool(compiled.search(v))).astype(int)
            # Whole words or phrases, so "vp" is not found inside "mvp"
            return values.map(lambda v: has_keyword(v, patterns)).astype(int)

        elif signal.signal_type == "recency":
            try:
                max_days = float(config.get("max_days", 30))
            except (TypeError, ValueError):
                return zeros
            dates = parse_dates(df[field])
            cutoff = self._now_for(df[field]) - timedelta(days=max_days)
            return (dates >= cutoff).fillna(False).astype(int)

        return zeros

    def _now_for(self, series: pd.Series) -> pd.Timestamp:
        """Now, on the clock the column uses: UTC when its dates carry a timezone, else local time."""
        aware = isinstance(series.dtype, pd.DatetimeTZDtype) or any(
            isinstance(v, str) and _HAS_TIMEZONE.search(v.strip()) for v in series.dropna().head(200).tolist())
        if aware:
            return pd.Timestamp.now(tz="UTC").tz_localize(None)
        return pd.Timestamp.now()

    def get_signal_summary(self, df: pd.DataFrame) -> dict:
        """Get summary of signal detection results."""
        signal_cols = [c for c in df.columns if str(c).startswith("signal_") and c not in
                       ("signal_score", "signal_strength", "signal_tier")]

        rows = len(df)
        summary = {}
        for col in signal_cols:
            name = col.replace("signal_", "", 1)
            detected = pd.to_numeric(df[col], errors="coerce").fillna(0)
            summary[name] = {
                "detected": int(detected.sum()),
                "rate": round(float(detected.mean()), 3) if rows else 0,
            }

        tier_dist = {}
        if "signal_tier" in df.columns:
            tier_dist = df["signal_tier"].value_counts().to_dict()

        avg_score = 0
        if "signal_score" in df.columns and rows:
            mean = pd.to_numeric(df["signal_score"], errors="coerce").mean()
            avg_score = round(float(mean), 1) if pd.notna(mean) else 0

        return {
            "total_records": rows,
            "signals_evaluated": len(self.signals),
            "signal_breakdown": summary,
            "tier_distribution": {str(k): int(v) for k, v in tier_dist.items()},
            "avg_signal_score": avg_score,
        }

    def list_signals(self) -> list[dict]:
        return [s.to_dict() for s in self.signals]
