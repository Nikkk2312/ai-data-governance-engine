"""A/B testing for AI models — compare outputs across prompts/models."""

from __future__ import annotations

from datetime import datetime
from collections import defaultdict
import random
import hashlib


class ABTestManager:
    """Manages A/B tests for prompts, models, and scoring configurations."""

    def __init__(self):
        self.tests: dict[str, dict] = {}
        self.results: dict[str, list[dict]] = defaultdict(list)  # test_id -> results
        self.active_tests: set[str] = set()

    def create_test(self, test_id: str, name: str, variants: list[dict],
                    traffic_split: list[float] = None,
                    metric: str = "conversion", goal: str = "maximize") -> dict:
        """Create a new A/B test.

        variants: [{"id": "A", "config": {...}}, {"id": "B", "config": {...}}]
        traffic_split: [0.5, 0.5] for 50/50 split
        """
        if not variants or len(variants) < 2:
            return {"error": "Need at least 2 variants"}

        if traffic_split is None:
            traffic_split = [1.0 / len(variants)] * len(variants)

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
        }
        self.active_tests.add(test_id)
        return self.tests[test_id]

    def get_variant(self, test_id: str, subject_id: str = None) -> dict:
        """Get the assigned variant for a subject (deterministic by subject_id)."""
        if test_id not in self.tests:
            return {"error": "Test not found"}

        test = self.tests[test_id]
        if test["status"] != "active":
            return {"error": "Test is not active"}

        # Deterministic assignment based on subject_id
        if subject_id:
            hash_input = f"{test_id}:{subject_id}"
            hash_val = int(hashlib.md5(hash_input.encode()).hexdigest(), 16)
            bucket = (hash_val % 1000) / 1000.0
        else:
            bucket = random.random()

        # Assign to variant based on traffic split
        cumulative = 0.0
        selected_variant = test["variants"][-1]
        for i, variant in enumerate(test["variants"]):
            cumulative += test["traffic_split"][i]
            if bucket < cumulative:
                selected_variant = variant
                break

        test["total_impressions"] += 1
        test["variant_impressions"][selected_variant["id"]] += 1

        return {
            "test_id": test_id,
            "variant_id": selected_variant["id"],
            "config": selected_variant.get("config", {}),
            "subject_id": subject_id,
        }

    def record_result(self, test_id: str, variant_id: str, metric_value: float,
                      converted: bool = False, metadata: dict = None) -> dict:
        """Record a result for a test variant."""
        if test_id not in self.tests:
            return {"error": "Test not found"}

        test = self.tests[test_id]
        result = {
            "variant_id": variant_id,
            "metric_value": metric_value,
            "converted": converted,
            "metadata": metadata or {},
            "timestamp": datetime.now().isoformat(),
        }
        self.results[test_id].append(result)

        test["variant_metric_sum"][variant_id] += metric_value
        if converted:
            test["variant_conversions"][variant_id] += 1

        return result

    def get_test_results(self, test_id: str) -> dict:
        """Get current results for a test."""
        if test_id not in self.tests:
            return {"error": "Test not found"}

        test = self.tests[test_id]
        variant_results = {}

        for variant in test["variants"]:
            vid = variant["id"]
            impressions = test["variant_impressions"].get(vid, 0)
            conversions = test["variant_conversions"].get(vid, 0)
            metric_sum = test["variant_metric_sum"].get(vid, 0.0)

            variant_results[vid] = {
                "impressions": impressions,
                "conversions": conversions,
                "conversion_rate": round(conversions / max(impressions, 1), 4),
                "avg_metric": round(metric_sum / max(impressions, 1), 4),
                "total_metric": round(metric_sum, 4),
            }

        # Determine leader
        leader = None
        best_metric = -float('inf') if test["goal"] == "maximize" else float('inf')

        for vid, stats in variant_results.items():
            metric = stats["avg_metric"]
            if test["goal"] == "maximize" and metric > best_metric:
                best_metric = metric
                leader = vid
            elif test["goal"] == "minimize" and metric < best_metric:
                best_metric = metric
                leader = vid

        # Statistical significance (simplified)
        significance = self._compute_significance(test, variant_results)

        return {
            "test_id": test_id,
            "name": test["name"],
            "status": test["status"],
            "total_impressions": test["total_impressions"],
            "variants": variant_results,
            "leader": leader,
            "statistically_significant": significance,
            "recommendation": self._get_recommendation(test, variant_results, leader, significance),
        }

    def conclude_test(self, test_id: str, winner: str = None) -> dict:
        """Conclude a test and declare a winner."""
        if test_id not in self.tests:
            return {"error": "Test not found"}

        test = self.tests[test_id]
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

    def _compute_significance(self, test: dict, results: dict) -> bool:
        """Simplified significance check (need 100+ samples per variant)."""
        for vid, stats in results.items():
            if stats["impressions"] < 100:
                return False
        return True

    def _get_recommendation(self, test: dict, results: dict, leader: str,
                            significant: bool) -> str:
        if not leader:
            return "Insufficient data"
        if not significant:
            return f"Variant {leader} is leading but not yet statistically significant. Continue collecting data."
        return f"Variant {leader} is the winner. Consider concluding and adopting this variant."
