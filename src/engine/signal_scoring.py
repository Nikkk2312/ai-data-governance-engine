"""Signal-based scoring: add up weighted buying signals per account, with recency decay.

Every signal carries a weight, a strength and a timestamp. A signal loses half
of its value every ``half_life_days`` days (30 by default). Signal bundles add
their bonus to the score of an account that qualifies for them.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from collections import defaultdict

DEFAULT_HALF_LIFE_DAYS = 30
SURGE_THRESHOLD = 3

_USE_DEFAULT = object()


def _number(value, default: float) -> float:
    """A value as a number. Missing, non-numeric and NaN values give the default."""
    if value is None or isinstance(value, bool):
        return default
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return default if number != number else number


def _as_time(value) -> datetime | None:
    """A datetime or ISO text as a naive datetime, or None when it cannot be read."""
    if isinstance(value, datetime):
        moment = value
    elif isinstance(value, str) and value.strip():
        try:
            moment = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        except ValueError:
            return None
    else:
        return None
    if moment.tzinfo is not None:
        moment = moment.astimezone().replace(tzinfo=None)
    return moment


class SignalScorer:
    """Scores leads/accounts based on aggregated buying signals."""

    def __init__(self):
        self.signal_weights: dict[str, float] = {
            "website_visit": 5.0,
            "pricing_page_visit": 15.0,
            "demo_request": 25.0,
            "content_download": 8.0,
            "email_open": 2.0,
            "email_click": 5.0,
            "form_submit": 20.0,
            "job_posting": 10.0,
            "funding_event": 15.0,
            "leadership_change": 12.0,
            "technology_adoption": 8.0,
            "hiring_surge": 10.0,
            "competitor_mention": 7.0,
            "review_site_activity": 6.0,
            "social_engagement": 3.0,
            "event_attendance": 10.0,
            "champion_job_change": 20.0,
            "expansion_signal": 8.0,
            "intent_topic_surge": 15.0,
            "webinar_attendance": 12.0,
        }
        self.half_life_days: float | None = DEFAULT_HALF_LIFE_DAYS
        self.account_signals: dict[str, list[dict]] = defaultdict(list)
        self.signal_bundles: dict[str, dict] = {}
        self.scored_accounts: dict[str, dict] = {}

    def record_signal(self, account: str, signal_type: str, strength: float = 1.0,
                      source: str = "", details: str = "", timestamp=None) -> dict:
        """Record a buying signal for an account.

        ``timestamp`` is when the signal happened (a datetime or ISO text).
        Left out, or unreadable, it is the time of this call.
        """
        happened = _as_time(timestamp) or datetime.now()
        signal = {
            "type": signal_type,
            "strength": _number(strength, 1.0),
            "source": source,
            "details": details,
            "timestamp": happened.isoformat(),
            "weight": _number(self.signal_weights.get(signal_type), 5.0),
        }
        self.account_signals[account].append(signal)
        return signal

    def _decay(self, signal: dict, now: datetime, half_life_days) -> float:
        """The share of a signal's value that is left: 1.0 when new, 0.5 after one half-life."""
        half_life = _number(half_life_days, 0.0)
        if half_life <= 0:
            return 1.0
        happened = _as_time(signal.get("timestamp"))
        if happened is None:
            return 1.0
        age_days = max((now - happened).total_seconds(), 0.0) / 86400
        return 0.5 ** (age_days / half_life)

    def score_account(self, account: str, half_life_days=_USE_DEFAULT) -> dict:
        """Calculate the signal-based score for an account.

        Each signal counts weight x strength x recency decay. Pass
        ``half_life_days=None`` to score without decay.
        """
        if half_life_days is _USE_DEFAULT:
            half_life_days = self.half_life_days
        signals = self.account_signals.get(account, [])
        if not signals:
            return {"account": account, "score": 0, "signals": 0, "total_signals": 0, "tier": "D"}

        now = datetime.now()
        total_score = 0.0
        undecayed_score = 0.0
        signal_breakdown = defaultdict(lambda: {"count": 0, "score": 0.0})

        for signal in signals:
            full_value = _number(signal.get("weight"), 5.0) * _number(signal.get("strength"), 1.0)
            value = full_value * self._decay(signal, now, half_life_days)
            undecayed_score += full_value
            total_score += value
            signal_breakdown[signal["type"]]["count"] += 1
            signal_breakdown[signal["type"]]["score"] += value

        bundles = self.check_bundles(account)
        bundle_bonus = sum(_number(b.get("bonus_score"), 0.0) for b in bundles)
        total_score += bundle_bonus

        # Normalize to 0-100
        normalized = max(0.0, min(total_score, 100.0))

        # Tier assignment
        if normalized >= 80:
            tier = "A"
        elif normalized >= 60:
            tier = "B"
        elif normalized >= 30:
            tier = "C"
        else:
            tier = "D"

        result = {
            "account": account,
            "score": round(normalized, 1),
            "raw_score": round(total_score, 1),
            "undecayed_score": round(undecayed_score, 1),
            "half_life_days": half_life_days,
            "bundle_bonus": round(bundle_bonus, 1),
            "bundles_matched": bundles,
            "tier": tier,
            "total_signals": len(signals),
            "signal_breakdown": {
                kind: {"count": entry["count"], "score": round(entry["score"], 2)}
                for kind, entry in signal_breakdown.items()
            },
            "most_recent_signal": max(signals, key=lambda s: _as_time(s.get("timestamp")) or datetime.min),
            "scored_at": now.isoformat(),
        }
        self.scored_accounts[account] = result
        return result

    def score_all_accounts(self) -> dict:
        """Score all accounts with recorded signals."""
        results = {}
        for account in self.account_signals:
            results[account] = self.score_account(account)

        tier_dist = defaultdict(int)
        for r in results.values():
            tier_dist[r["tier"]] += 1

        return {
            "accounts_scored": len(results),
            "tier_distribution": dict(tier_dist),
            "top_accounts": sorted(
                results.values(), key=lambda x: x["score"], reverse=True
            )[:10],
        }

    def create_signal_bundle(self, bundle_id: str, name: str,
                             required_signals: list[str],
                             min_count: int = 2,
                             bonus_score: float = 20.0) -> dict:
        """Create a signal bundle (combined signals for higher confidence).

        An account that has at least ``min_count`` of the required signal types
        gets ``bonus_score`` added to its score.
        """
        if isinstance(required_signals, str):
            required_signals = [required_signals]
        self.signal_bundles[bundle_id] = {
            "id": bundle_id,
            "name": name,
            "required_signals": list(required_signals or []),
            "min_count": max(1, int(_number(min_count, 2))),
            "bonus_score": _number(bonus_score, 20.0),
        }
        return self.signal_bundles[bundle_id]

    def check_bundles(self, account: str) -> list[dict]:
        """Check which signal bundles an account qualifies for."""
        signals = self.account_signals.get(account, [])
        signal_types = [s["type"] for s in signals]
        signal_type_counts = defaultdict(int)
        for st in signal_types:
            signal_type_counts[st] += 1

        matched_bundles = []
        for bundle in self.signal_bundles.values():
            matches = sum(
                1 for req in bundle["required_signals"]
                if signal_type_counts.get(req, 0) >= 1
            )
            if matches >= bundle["min_count"]:
                matched_bundles.append({
                    "bundle": bundle["name"],
                    "bonus_score": bundle["bonus_score"],
                    "signals_matched": matches,
                    "required": len(bundle["required_signals"]),
                })

        return matched_bundles

    def get_surge_accounts(self, lookback_hours: int = 168) -> list[dict]:
        """Find accounts with a signal surge: three or more signals inside the lookback window."""
        hours = _number(lookback_hours, 168)
        cutoff = datetime.now() - timedelta(hours=max(hours, 0.0))
        surge_accounts = []

        for account, signals in self.account_signals.items():
            recent_signals = [
                s for s in signals
                if (_as_time(s.get("timestamp")) or datetime.min) >= cutoff
            ]
            recent = len(recent_signals)
            if recent >= SURGE_THRESHOLD:
                surge_accounts.append({
                    "account": account,
                    "signal_count": recent,
                    "signal_types": sorted({str(s["type"]) for s in recent_signals}),
                    "surge_strength": "high" if recent >= 7 else "medium" if recent >= 5 else "moderate",
                    "lookback_hours": hours,
                })

        surge_accounts.sort(key=lambda x: x["signal_count"], reverse=True)
        return surge_accounts

    def set_signal_weight(self, signal_type: str, weight: float) -> dict:
        number = _number(weight, float("nan"))
        if number != number:
            return {
                "signal_type": signal_type,
                "weight": self.signal_weights.get(signal_type),
                "error": "The weight must be a number. Nothing was changed.",
            }
        self.signal_weights[signal_type] = number
        return {"signal_type": signal_type, "weight": number}

    def get_signal_weights(self) -> dict:
        return self.signal_weights

    def get_account_signals(self, account: str, limit: int = 50) -> list[dict]:
        signals = self.account_signals.get(account, [])
        return signals[-limit:]

    def get_stats(self) -> dict:
        return {
            "total_accounts_tracked": len(self.account_signals),
            "total_signals_recorded": sum(len(s) for s in self.account_signals.values()),
            "signal_bundles": len(self.signal_bundles),
            "accounts_scored": len(self.scored_accounts),
            "half_life_days": self.half_life_days,
        }
