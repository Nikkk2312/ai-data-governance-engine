"""A/B test bookkeeping: assign subjects to variants, record results, compare variants.

This module only keeps the counts that callers report to it. It does not
run prompts or models itself.

Significance is a real two-proportion z-test on conversion rates (pooled
standard error, two-sided p-value, standard library only). It is reported
only when every compared variant has enough data for the normal
approximation: at least 5 expected conversions and 5 expected
non-conversions. Otherwise the result says "not enough data". With more than
two variants the leader is tested against each other variant and the
p-value is Bonferroni corrected.
"""

from __future__ import annotations

import hashlib
import math
import random
from collections import defaultdict
from datetime import datetime

ALPHA = 0.05
MIN_EXPECTED = 5  # expected conversions and non-conversions needed per variant

_TRUE_WORDS = {"true", "1", "yes", "y"}


def _as_bool(value) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in _TRUE_WORDS
    return bool(value)


def two_proportion_z_test(conversions_a: int, n_a: int, conversions_b: int, n_b: int) -> dict:
    """Two-sided two-proportion z-test with a pooled standard error.

    Returns "enough_data": False (and no p-value) when a group is empty or
    when the pooled rate gives fewer than 5 expected conversions or
    non-conversions in either group.
    """
    if n_a <= 0 or n_b <= 0:
        return {"enough_data": False, "z": None, "p_value": None,
                "reason": "A variant has no recorded samples"}

    pooled = (conversions_a + conversions_b) / (n_a + n_b)
    smallest = min(n_a * pooled, n_a * (1 - pooled), n_b * pooled, n_b * (1 - pooled))
    if smallest < MIN_EXPECTED:
        return {"enough_data": False, "z": None, "p_value": None,
                "reason": (f"Not enough data: each variant needs at least {MIN_EXPECTED} expected "
                           "conversions and non-conversions")}

    standard_error = math.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))
    z = (conversions_a / n_a - conversions_b / n_b) / standard_error
    p_value = math.erfc(abs(z) / math.sqrt(2))  # two-sided
    return {"enough_data": True, "z": round(z, 4), "p_value": round(p_value, 6), "reason": None}


class ABTestManager:
    """Keeps A/B tests: variant assignment, recorded results and a summary."""

    def __init__(self):
        self.tests: dict[str, dict] = {}
        self.results: dict[str, list[dict]] = defaultdict(list)  # test_id -> results
        self.active_tests: set[str] = set()
        self._assignments: dict[str, dict] = defaultdict(dict)  # test_id -> {subject_id: variant_id}

    def create_test(self, test_id: str, name: str, variants: list[dict],
                    traffic_split: list[float] = None,
                    metric: str = "conversion", goal: str = "maximize") -> dict:
        """Create a new A/B test.

        variants: [{"id": "A", "config": {...}}, {"id": "B", "config": {...}}]
        traffic_split: [0.5, 0.5] for 50/50 split. One share per variant,
        adding up to 1. A split that does not fit is refused with an "error".
        """
        if not variants or len(variants) < 2:
            return {"error": "Need at least 2 variants"}

        variant_ids = [v.get("id") if isinstance(v, dict) else None for v in variants]
        if any(vid is None or vid == "" for vid in variant_ids):
            return {"error": "Each variant needs an id"}
        if len(set(map(str, variant_ids))) != len(variant_ids):
            return {"error": "Variant ids must be different from each other"}

        if goal not in ("maximize", "minimize"):
            return {"error": f"goal must be 'maximize' or 'minimize', got {goal!r}"}

        if traffic_split is None:
            traffic_split = [1.0 / len(variants)] * len(variants)
        else:
            try:
                traffic_split = [float(share) for share in traffic_split]
            except (TypeError, ValueError):
                return {"error": "traffic_split must be a list of numbers"}
            if len(traffic_split) != len(variants):
                return {"error": f"traffic_split needs one share per variant ({len(variants)}), "
                                 f"got {len(traffic_split)}"}
            if any(share < 0 or share != share for share in traffic_split):
                return {"error": "traffic_split shares cannot be negative"}
            if abs(sum(traffic_split) - 1.0) > 0.01:
                return {"error": f"traffic_split must add up to 1, got {round(sum(traffic_split), 4)}"}

        self.tests[test_id] = {
            "id": test_id,
            "name": name,
            "variants": variants,
            "traffic_split": traffic_split,
            "metric": metric,
            "goal": goal,
            "status": "active",
            "created_at": datetime.now().isoformat(),
            "total_impressions": 0,
            "variant_impressions": defaultdict(int),
            "variant_conversions": defaultdict(int),
            "variant_metric_sum": defaultdict(float),
            "variant_results": defaultdict(int),
        }
        # A test created again under the same id starts from zero.
        self.results[test_id] = []
        self._assignments[test_id] = {}
        self.active_tests.add(test_id)
        return self.tests[test_id]

    def get_variant(self, test_id: str, subject_id: str = None) -> dict:
        """Get the assigned variant for a subject (deterministic by subject_id).

        A subject is counted as one impression, however often it asks.
        Calls without a subject_id are assigned at random and each one counts.
        """
        if test_id not in self.tests:
            return {"error": "Test not found"}

        test = self.tests[test_id]
        if test["status"] != "active":
            return {"error": "Test is not active"}

        variants = test["variants"]
        by_id = {v["id"]: v for v in variants}
        seen = self._assignments[test_id]

        if subject_id and subject_id in seen and seen[subject_id] in by_id:
            selected_variant = by_id[seen[subject_id]]
        else:
            # Deterministic assignment based on subject_id
            if subject_id:
                hash_input = f"{test_id}:{subject_id}"
                hash_val = int(hashlib.md5(hash_input.encode()).hexdigest(), 16)
                bucket = (hash_val % 1000) / 1000.0
            else:
                bucket = random.random()

            # Assign to variant based on traffic split. Any rounding remainder goes to the last variant.
            cumulative = 0.0
            selected_variant = variants[-1]
            for variant, share in zip(variants, test["traffic_split"]):
                cumulative += share
                if bucket < cumulative:
                    selected_variant = variant
                    break

            test["total_impressions"] += 1
            test["variant_impressions"][selected_variant["id"]] += 1
            if subject_id:
                seen[subject_id] = selected_variant["id"]

        return {
            "test_id": test_id,
            "variant_id": selected_variant["id"],
            "config": selected_variant.get("config", {}),
            "subject_id": subject_id,
        }

    def record_result(self, test_id: str, variant_id: str, metric_value: float,
                      converted: bool = False, metadata: dict = None) -> dict:
        """Record a result for a test variant.

        An unknown variant or a metric value that is not a number is refused
        with an "error" and nothing is recorded.
        """
        if test_id not in self.tests:
            return {"error": "Test not found"}

        test = self.tests[test_id]
        if variant_id not in {v["id"] for v in test["variants"]}:
            return {"error": f"Unknown variant {variant_id!r} for test {test_id!r}"}

        try:
            metric_value = float(0 if metric_value is None else metric_value)
        except (TypeError, ValueError):
            return {"error": f"metric_value must be a number, got {metric_value!r}"}
        if not math.isfinite(metric_value):
            return {"error": "metric_value must be a finite number"}
        converted = _as_bool(converted)

        result = {
            "variant_id": variant_id,
            "metric_value": metric_value,
            "converted": converted,
            "metadata": metadata or {},
            "timestamp": datetime.now().isoformat(),
        }
        self.results[test_id].append(result)

        test["variant_metric_sum"][variant_id] += metric_value
        test["variant_results"][variant_id] += 1
        if converted:
            test["variant_conversions"][variant_id] += 1

        return result

    def get_test_results(self, test_id: str) -> dict:
        """Get current results for a test.

        "sample_size" is the larger of impressions and recorded results, so
        results recorded without a get_variant call still have a base and a
        conversion rate can never be above 1. "significance" holds the
        details of the z-test, or says why it was not run.
        """
        if test_id not in self.tests:
            return {"error": "Test not found"}

        test = self.tests[test_id]
        variant_results = {}

        for variant in test["variants"]:
            vid = variant["id"]
            impressions = test["variant_impressions"].get(vid, 0)
            conversions = test["variant_conversions"].get(vid, 0)
            metric_sum = test["variant_metric_sum"].get(vid, 0.0)
            recorded = test.get("variant_results", {}).get(vid, 0)
            sample_size = max(impressions, recorded)

            variant_results[vid] = {
                "impressions": impressions,
                "results_recorded": recorded,
                "sample_size": sample_size,
                "conversions": conversions,
                "conversion_rate": round(conversions / sample_size, 4) if sample_size else 0.0,
                "avg_metric": round(metric_sum / sample_size, 4) if sample_size else 0.0,
                "total_metric": round(metric_sum, 4),
            }

        leader = self._leader(test, variant_results)
        details = self._significance_details(test, variant_results, leader)
        significance = bool(details["significant"])

        return {
            "test_id": test_id,
            "name": test["name"],
            "status": test["status"],
            "total_impressions": test["total_impressions"],
            "variants": variant_results,
            "leader": leader,
            "statistically_significant": significance,
            "p_value": details["p_value"],
            "significance": details,
            "recommendation": self._get_recommendation(test, variant_results, leader, significance, details),
        }

    def conclude_test(self, test_id: str, winner: str = None) -> dict:
        """Conclude a test and declare a winner. The winner must be one of the test's variants."""
        if test_id not in self.tests:
            return {"error": "Test not found"}

        test = self.tests[test_id]
        if winner is not None and winner not in {v["id"] for v in test["variants"]}:
            return {"error": f"Unknown variant {winner!r} for test {test_id!r}"}

        test["status"] = "concluded"
        test["concluded_at"] = datetime.now().isoformat()
        test["winner"] = winner
        self.active_tests.discard(test_id)

        return {
            "test_id": test_id,
            "status": "concluded",
            "winner": winner,
        }

    def list_tests(self, status: str = None) -> list[dict]:
        tests = list(self.tests.values())
        if status:
            tests = [t for t in tests if t["status"] == status]
        return [
            {
                "id": t["id"],
                "name": t["name"],
                "status": t["status"],
                "variants": len(t["variants"]),
                "total_impressions": t["total_impressions"],
                "created_at": t["created_at"],
            }
            for t in tests
        ]

    def get_stats(self) -> dict:
        return {
            "total_tests": len(self.tests),
            "active_tests": len(self.active_tests),
            "concluded_tests": sum(1 for t in self.tests.values() if t["status"] == "concluded"),
            "total_results_recorded": sum(len(r) for r in self.results.values()),
        }

    @staticmethod
    def _ranking_key(test: dict) -> str:
        """What the leader is ranked on: the conversion rate for a conversion test, else the average metric."""
        return "conversion_rate" if str(test.get("metric", "")).lower() in ("conversion", "conversion_rate") \
            else "avg_metric"

    def _leader(self, test: dict, results: dict) -> str | None:
        """The variant that is ahead, or None while no result has been recorded for the test."""
        if not any(stats["results_recorded"] for stats in results.values()):
            return None
        with_data = {vid: stats for vid, stats in results.items() if stats["sample_size"] > 0}
        key = self._ranking_key(test)
        pick = max if test["goal"] == "maximize" else min
        best = pick(stats[key] for stats in with_data.values())
        for vid, stats in with_data.items():  # the first variant wins a tie
            if stats[key] == best:
                return vid
        return None

    def _significance_details(self, test: dict, results: dict, leader: str | None) -> dict:
        """Run the z-test for the leader against each other variant."""
        details = {
            "test": "two_proportion_z_test",
            "metric": "conversion_rate",
            "alpha": ALPHA,
            "tested": False,
            "enough_data": False,
            "significant": False,
            "p_value": None,
            "z": None,
            "compared_with": None,
            "reason": None,
        }

        if leader is None:
            details["reason"] = "No results recorded yet"
            return details
        if self._ranking_key(test) != "conversion_rate":
            details["reason"] = (f"No significance test is run for the metric {test.get('metric')!r}. "
                                 "Only conversion rates are tested")
            return details

        lead = results[leader]
        others = [vid for vid in results if vid != leader]
        worst = None
        for vid in others:
            other = results[vid]
            outcome = two_proportion_z_test(lead["conversions"], lead["sample_size"],
                                            other["conversions"], other["sample_size"])
            if not outcome["enough_data"]:
                details["reason"] = outcome["reason"]
                details["compared_with"] = vid
                return details
            if worst is None or outcome["p_value"] > worst[1]["p_value"]:
                worst = (vid, outcome)

        if worst is None:
            details["reason"] = "No other variant to compare with"
            return details

        vid, outcome = worst
        p_value = min(1.0, outcome["p_value"] * len(others))  # Bonferroni when more than two variants
        details.update(
            tested=True,
            enough_data=True,
            significant=p_value < ALPHA,
            p_value=round(p_value, 6),
            z=outcome["z"],
            compared_with=vid,
            comparisons=len(others),
        )
        return details

    def _compute_significance(self, test: dict, results: dict) -> bool:
        """True when the leader's conversion rate differs at the 5% level (two-proportion z-test)."""
        leader = self._leader(test, results)
        return bool(self._significance_details(test, results, leader)["significant"])

    def _get_recommendation(self, test: dict, results: dict, leader: str,
                            significant: bool, details: dict = None) -> str:
        if not leader:
            return "Insufficient data"
        details = details or self._significance_details(test, results, leader)
        if not details["tested"]:
            return (f"Variant {leader} is ahead. No significance result: {details['reason']}. "
                    "Continue collecting data.")
        if not significant:
            return (f"Variant {leader} is ahead, but the difference is not statistically significant "
                    f"(p = {details['p_value']:.3f}). Continue collecting data.")
        return (f"Variant {leader} is ahead and the difference in conversion rate is statistically "
                f"significant (p = {details['p_value']:.3f}). Consider concluding and adopting this variant.")
