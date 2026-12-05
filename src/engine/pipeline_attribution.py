"""Pipeline attribution: track which scores and signals were present on pipeline.

Totals are rebuilt from the stored opportunities each time something changes,
so recording the same opportunity again, or marking it won twice, never counts
it twice.
"""

from __future__ import annotations

from datetime import datetime, timezone
from collections import defaultdict

from engine.columns import is_filled, text

# For the "time_decay" model: a touch this many days older than the latest one gets half its weight
DEFAULT_HALF_LIFE_DAYS = 7.0


def _amount(value) -> float:
    """An amount as a number. Missing or unreadable amounts count as 0."""
    if isinstance(value, bool) or not is_filled(value):
        return 0.0
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return 0.0 if number != number else number


def _parse_time(value) -> datetime | None:
    """A timestamp as UTC without tzinfo, or None when it cannot be read."""
    if not is_filled(value):
        return None
    try:
        stamp = datetime.fromisoformat(text(value).replace("Z", "+00:00"))
    except (ValueError, TypeError):
        return None
    if stamp.tzinfo is not None:
        stamp = stamp.astimezone(timezone.utc).replace(tzinfo=None)
    return stamp


class PipelineAttributor:
    """Attributes pipeline/revenue to scoring models and signals."""

    def __init__(self):
        self.opportunities: dict[str, dict] = {}
        self.touchpoints: dict[str, list[dict]] = defaultdict(list)  # opp_id -> touchpoints
        self.model_attribution: dict[str, dict] = {}
        self.signal_attribution: dict[str, dict] = {}
        self._rebuild()

    def _rebuild(self):
        """Recompute the model and signal totals from the opportunities on record."""
        models = defaultdict(lambda: {"pipeline": 0.0, "deals": 0, "won": 0, "revenue": 0.0})
        signals = defaultdict(lambda: {"pipeline": 0.0, "deals": 0, "influenced": 0})
        for opp in self.opportunities.values():
            amount = _amount(opp.get("amount"))
            won = opp.get("stage") == "won"
            for model in opp.get("scores_at_creation") or {}:
                models[model]["pipeline"] += amount
                models[model]["deals"] += 1
                if won:
                    models[model]["won"] += 1
                    models[model]["revenue"] += amount
            for signal in dict.fromkeys(opp.get("signals_at_creation") or []):
                signals[signal]["pipeline"] += amount
                signals[signal]["deals"] += 1
                signals[signal]["influenced"] += 1
        self.model_attribution = models
        self.signal_attribution = signals

    def record_opportunity(self, opp_id: str, account: str, amount: float,
                           stage: str = "open", source: str = "inbound",
                           scores: dict = None, signals: list[str] = None) -> dict:
        """Record a pipeline opportunity with attribution data.

        Recording an id that is already known replaces the earlier entry.
        """
        earlier = self.opportunities.get(opp_id)
        now = datetime.now().isoformat()
        self.opportunities[opp_id] = {
            "id": opp_id,
            "account": account,
            "amount": _amount(amount),
            "stage": stage,
            "source": source,
            "scores_at_creation": scores or {},
            "signals_at_creation": signals or [],
            "created_at": earlier["created_at"] if earlier else now,
            "updated_at": now,
        }
        self._rebuild()
        return self.opportunities[opp_id]

    def record_touchpoint(self, opp_id: str, touchpoint_type: str,
                          source: str, details: str = "", timestamp: str = None) -> dict:
        """Record a touchpoint on an opportunity.

        ``timestamp`` is when the touch happened (ISO format). It defaults to
        now. The "time_decay" attribution model reads it.
        """
        tp = {
            "type": touchpoint_type,
            "source": source,
            "details": details,
            "timestamp": text(timestamp) if _parse_time(timestamp) else datetime.now().isoformat(),
        }
        self.touchpoints[opp_id].append(tp)
        return tp

    def update_stage(self, opp_id: str, new_stage: str, amount: float = None) -> dict:
        """Update opportunity stage."""
        if opp_id not in self.opportunities:
            return {"error": "Opportunity not found"}

        opp = self.opportunities[opp_id]
        old_stage = opp["stage"]
        opp["stage"] = new_stage
        opp["updated_at"] = datetime.now().isoformat()

        if amount is not None:
            opp["amount"] = _amount(amount)

        self._rebuild()
        return {"opp_id": opp_id, "old_stage": old_stage, "new_stage": new_stage}

    def get_model_attribution(self) -> dict:
        """Get attribution report by scoring model."""
        report = {}
        for model, data in self.model_attribution.items():
            win_rate = data["won"] / data["deals"] if data["deals"] > 0 else 0
            report[model] = {
                "total_pipeline": round(data["pipeline"], 2),
                "total_deals": data["deals"],
                "won_deals": data["won"],
                "revenue_won": round(data["revenue"], 2),
                "win_rate": round(win_rate, 3),
            }
        return report

    def get_signal_attribution(self) -> dict:
        """Get attribution report by signal type."""
        report = {}
        for signal, data in self.signal_attribution.items():
            report[signal] = {
                "total_pipeline_influenced": round(data["pipeline"], 2),
                "deals_influenced": data["influenced"],
            }
        return report

    def get_source_attribution(self) -> dict:
        """Get attribution by lead source."""
        by_source = defaultdict(lambda: {"pipeline": 0.0, "deals": 0, "won": 0, "revenue": 0.0})
        for opp in self.opportunities.values():
            src = opp.get("source", "unknown")
            amount = _amount(opp.get("amount"))
            by_source[src]["pipeline"] += amount
            by_source[src]["deals"] += 1
            if opp["stage"] == "won":
                by_source[src]["won"] += 1
                by_source[src]["revenue"] += amount

        return {
            src: {
                "pipeline": round(d["pipeline"], 2),
                "deals": d["deals"],
                "won": d["won"],
                "revenue": round(d["revenue"], 2),
                "win_rate": round(d["won"] / d["deals"], 3) if d["deals"] > 0 else 0,
            }
            for src, d in by_source.items()
        }

    def get_multi_touch_attribution(self, opp_id: str, model: str = "linear",
                                    half_life_days: float = DEFAULT_HALF_LIFE_DAYS) -> dict:
        """Calculate multi-touch attribution for an opportunity.

        Models: linear, first_touch, last_touch, u_shaped and time_decay.
        "time_decay" weights each touch by its age against the latest touch:
        a touch ``half_life_days`` older gets half the weight. Touches recorded
        at the same moment share the credit equally.
        """
        if opp_id not in self.opportunities:
            return {"error": "Opportunity not found"}

        opp = self.opportunities[opp_id]
        touches = self.touchpoints.get(opp_id, [])

        if not touches:
            return {"opp_id": opp_id, "attribution": {}, "model": model}

        amount = _amount(opp["amount"])
        attribution = {}
        known_models = ("linear", "first_touch", "last_touch", "time_decay", "u_shaped")

        if model == "linear":
            # Equal credit to all touchpoints
            credit = amount / len(touches)
            for tp in touches:
                src = tp["source"]
                attribution[src] = attribution.get(src, 0) + credit

        elif model == "first_touch":
            attribution[touches[0]["source"]] = amount

        elif model == "last_touch":
            attribution[touches[-1]["source"]] = amount

        elif model == "time_decay":
            # More recent touches get more credit, by their real timestamps
            times = [_parse_time(tp.get("timestamp")) for tp in touches]
            known = [t for t in times if t is not None]
            latest = max(known) if known else None
            try:
                half_life = float(half_life_days)
            except (TypeError, ValueError):
                half_life = DEFAULT_HALF_LIFE_DAYS
            if half_life <= 0:
                half_life = DEFAULT_HALF_LIFE_DAYS
            weights = []
            for stamp in times:
                age_days = (latest - stamp).total_seconds() / 86400 if stamp is not None and latest else 0.0
                weights.append(0.5 ** (age_days / half_life))
            total_weight = sum(weights)
            for tp, weight in zip(touches, weights):
                src = tp["source"]
                attribution[src] = attribution.get(src, 0) + amount * weight / total_weight

        elif model == "u_shaped":
            # First and last get 40% each, rest share 20%
            if len(touches) == 1:
                attribution[touches[0]["source"]] = amount
            elif len(touches) == 2:
                attribution[touches[0]["source"]] = amount * 0.5
                attribution[touches[1]["source"]] = attribution.get(touches[1]["source"], 0) + amount * 0.5
            else:
                attribution[touches[0]["source"]] = amount * 0.4
                attribution[touches[-1]["source"]] = attribution.get(touches[-1]["source"], 0) + amount * 0.4
                middle_credit = (amount * 0.2) / (len(touches) - 2)
                for tp in touches[1:-1]:
                    attribution[tp["source"]] = attribution.get(tp["source"], 0) + middle_credit

        result = {
            "opp_id": opp_id,
            "amount": amount,
            "model": model,
            "touchpoints": len(touches),
            "attribution": {k: round(v, 2) for k, v in attribution.items()},
        }
        if model not in known_models:
            result["error"] = f"Unknown attribution model '{model}'. Options: {', '.join(known_models)}."
        return result

    def get_dashboard(self) -> dict:
        """Get pipeline attribution dashboard."""
        total_pipeline = sum(_amount(o["amount"]) for o in self.opportunities.values())
        won_pipeline = sum(
            _amount(o["amount"]) for o in self.opportunities.values() if o["stage"] == "won"
        )
        return {
            "total_opportunities": len(self.opportunities),
            "total_pipeline": round(total_pipeline, 2),
            "won_revenue": round(won_pipeline, 2),
            "win_rate": round(
                sum(1 for o in self.opportunities.values() if o["stage"] == "won")
                / max(len(self.opportunities), 1), 3
            ),
            "model_attribution": self.get_model_attribution(),
            "signal_attribution": self.get_signal_attribution(),
            "source_attribution": self.get_source_attribution(),
        }
