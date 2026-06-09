"""Pipeline attribution — track which scores and signals drove pipeline."""

from __future__ import annotations

from datetime import datetime
from collections import defaultdict


class PipelineAttributor:
    """Attributes pipeline/revenue to scoring models and signals."""

    def __init__(self):
        self.opportunities: dict[str, dict] = {}
        self.touchpoints: dict[str, list[dict]] = defaultdict(list)  # opp_id -> touchpoints
        self.model_attribution: dict[str, dict] = defaultdict(
            lambda: {"pipeline": 0.0, "deals": 0, "won": 0, "revenue": 0.0}
        )
        self.signal_attribution: dict[str, dict] = defaultdict(
            lambda: {"pipeline": 0.0, "deals": 0, "influenced": 0}
        )

    def record_opportunity(self, opp_id: str, account: str, amount: float,
                           stage: str = "open", source: str = "inbound",
                           scores: dict = None, signals: list[str] = None) -> dict:
        """Record a pipeline opportunity with attribution data."""
        self.opportunities[opp_id] = {
            "id": opp_id,
            "account": account,
            "amount": amount,
            "stage": stage,
            "source": source,
            "scores_at_creation": scores or {},
            "signals_at_creation": signals or [],
            "created_at": datetime.now().isoformat(),
            "updated_at": datetime.now().isoformat(),
        }

        # Attribute to scoring models
        if scores:
            for model, score_val in scores.items():
                self.model_attribution[model]["pipeline"] += amount
                self.model_attribution[model]["deals"] += 1

        # Attribute to signals
        if signals:
            for signal in signals:
                self.signal_attribution[signal]["pipeline"] += amount
                self.signal_attribution[signal]["deals"] += 1
                self.signal_attribution[signal]["influenced"] += 1

        return self.opportunities[opp_id]

    def record_touchpoint(self, opp_id: str, touchpoint_type: str,
                          source: str, details: str = "") -> dict:
        """Record a touchpoint on an opportunity."""
        tp = {
            "type": touchpoint_type,
            "source": source,
            "details": details,
            "timestamp": datetime.now().isoformat(),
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
            opp["amount"] = amount

        # Track won deals
        if new_stage == "won":
            for model in opp.get("scores_at_creation", {}):
                self.model_attribution[model]["won"] += 1
                self.model_attribution[model]["revenue"] += opp["amount"]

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
            by_source[src]["pipeline"] += opp["amount"]
            by_source[src]["deals"] += 1
            if opp["stage"] == "won":
                by_source[src]["won"] += 1
                by_source[src]["revenue"] += opp["amount"]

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

    def get_multi_touch_attribution(self, opp_id: str, model: str = "linear") -> dict:
        """Calculate multi-touch attribution for an opportunity."""
        if opp_id not in self.opportunities:
            return {"error": "Opportunity not found"}

        opp = self.opportunities[opp_id]
        touches = self.touchpoints.get(opp_id, [])

        if not touches:
            return {"opp_id": opp_id, "attribution": {}, "model": model}

        amount = opp["amount"]
        attribution = {}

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
            # More recent touches get more credit
            total_weight = sum(i + 1 for i in range(len(touches)))
            for i, tp in enumerate(touches):
                weight = (i + 1) / total_weight
                src = tp["source"]
                attribution[src] = attribution.get(src, 0) + amount * weight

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

        return {
            "opp_id": opp_id,
            "amount": amount,
            "model": model,
            "touchpoints": len(touches),
            "attribution": {k: round(v, 2) for k, v in attribution.items()},
        }

    def get_dashboard(self) -> dict:
        """Get pipeline attribution dashboard."""
        total_pipeline = sum(o["amount"] for o in self.opportunities.values())
        won_pipeline = sum(
            o["amount"] for o in self.opportunities.values() if o["stage"] == "won"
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
