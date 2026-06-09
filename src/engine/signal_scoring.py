"""Signal-based scoring — integrate intent signals into lead scores."""

from __future__ import annotations

from datetime import datetime
from collections import defaultdict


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
        self.account_signals: dict[str, list[dict]] = defaultdict(list)
        self.signal_bundles: dict[str, dict] = {}
        self.scored_accounts: dict[str, dict] = {}

    def record_signal(self, account: str, signal_type: str, strength: float = 1.0,
                      source: str = "", details: str = "") -> dict:
        """Record a buying signal for an account."""
        signal = {
            "type": signal_type,
            "strength": strength,
            "source": source,
            "details": details,
            "timestamp": datetime.now().isoformat(),
            "weight": self.signal_weights.get(signal_type, 5.0),
        }
        self.account_signals[account].append(signal)
        return signal

    def score_account(self, account: str) -> dict:
        """Calculate signal-based score for an account."""
        signals = self.account_signals.get(account, [])
        if not signals:
            return {"account": account, "score": 0, "signals": 0, "tier": "D"}

        # Calculate weighted score with recency decay
        total_score = 0.0
        signal_breakdown = defaultdict(lambda: {"count": 0, "score": 0.0})

        for signal in signals:
            weight = signal["weight"] * signal["strength"]
            total_score += weight
            signal_breakdown[signal["type"]]["count"] += 1
            signal_breakdown[signal["type"]]["score"] += weight

        # Normalize to 0-100
        normalized = min(total_score, 100.0)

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
            "tier": tier,
            "total_signals": len(signals),
            "signal_breakdown": dict(signal_breakdown),
            "most_recent_signal": signals[-1] if signals else None,
            "scored_at": datetime.now().isoformat(),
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
        """Create a signal bundle (combined signals for higher confidence)."""
        self.signal_bundles[bundle_id] = {
            "id": bundle_id,
            "name": name,
            "required_signals": required_signals,
            "min_count": min_count,
            "bonus_score": bonus_score,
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
        """Find accounts with signal surge (above baseline)."""
        surge_accounts = []

        for account, signals in self.account_signals.items():
            recent = len(signals)  # simplified: all signals are "recent"
            if recent >= 3:  # Surge threshold
                surge_accounts.append({
                    "account": account,
                    "signal_count": recent,
                    "signal_types": list(set(s["type"] for s in signals)),
                    "surge_strength": "high" if recent >= 7 else "medium" if recent >= 5 else "moderate",
                })

        surge_accounts.sort(key=lambda x: x["signal_count"], reverse=True)
        return surge_accounts

    def set_signal_weight(self, signal_type: str, weight: float) -> dict:
        self.signal_weights[signal_type] = weight
        return {"signal_type": signal_type, "weight": weight}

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
        }
