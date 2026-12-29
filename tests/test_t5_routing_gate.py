from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.sigroute.ablation.routing_gate import (
    ScoredPredictionCache,
    analyze_causal_prefixes,
    decoded_oracle_report,
    decoded_regret_report,
    decide_oracle_gate,
    final_direction_report,
    route_vs_own_oracle_report,
)
from src.sigroute.evaluation.metrics_text import exact_match_score


class _FakePredictionCache:
    def __init__(self, values):
        self.values = values

    def get(self, task: str, expert_idx: int):
        return self.values.get((task, expert_idx))


class _FakeRouter:
    def __init__(self, round_idx: int):
        self.round_idx = round_idx

    def route(self, embeddings):
        if self.round_idx == 1:
            values = ["a"] * len(embeddings)
        elif float(np.asarray(embeddings).mean()) < 0.5:
            values = ["a", "b"]
        else:
            values = ["b", "b"]
        return np.asarray(values, dtype=object), np.zeros((len(values), self.round_idx))


class RoutingGateDiagnosticsTest(unittest.TestCase):
    def setUp(self):
        self.tasks = ["a", "b", "c"]
        self.references = {
            "a": ["yes", "yes"],
            "b": ["yes", "no"],
            "c": ["cat", "dog"],
        }

    def _scored(self, values):
        return ScoredPredictionCache(
            _FakePredictionCache(values),
            self.references,
            lambda prediction, reference: float(exact_match_score(prediction, reference)),
        )

    def test_direction_names_are_arrival_explicit(self):
        decisions = {"a": [0, 2], "b": [0, 1], "c": [2, 1]}
        report = final_direction_report(self.tasks, decisions)
        self.assertEqual(report["correct"], 3)
        self.assertEqual(report["old_query_to_newer_expert"], 1)
        self.assertEqual(report["new_query_to_older_expert"], 2)
        self.assertEqual(report["errors"], 3)

    def test_causal_retention_counts_only_new_node_capture(self):
        tasks = ["a", "b"]
        embeddings = {
            "a": np.zeros((2, 3), dtype=np.float32),
            "b": np.ones((2, 3), dtype=np.float32),
        }
        with patch(
            "src.sigroute.ablation.routing_gate._load_prefix_router",
            side_effect=[_FakeRouter(1), _FakeRouter(2)],
        ):
            retention, performance, decisions = analyze_causal_prefixes(
                Path("unused"), tasks, embeddings, None
            )
        self.assertIsNone(performance)
        self.assertEqual(decisions, {"a": [0, 1], "b": [1, 1]})
        self.assertEqual(retention["new_node_capture_transitions"], 1)
        self.assertEqual(retention["recovery_transitions"], 0)
        self.assertAlmostEqual(retention["own_task_capture_drop"], 0.25)

    def test_decoded_regret_splits_harmful_neutral_and_beneficial(self):
        # a->b is harmful: own says yes, b says no.
        # b->a is beneficial: own says wrong, a says yes.
        # c->b is neutral: both say dog.
        decisions = {"a": [1, 0], "b": [0, 1], "c": [2, 1]}
        values = {
            ("a", 0): ["yes", "yes"],
            ("a", 1): ["no", "yes"],
            ("b", 1): ["no", "no"],
            ("b", 0): ["yes", "no"],
            ("c", 2): ["cat", "dog"],
            ("c", 1): ["cat", "dog"],
        }
        report = decoded_regret_report(self.tasks, decisions, self._scored(values))
        self.assertEqual(report["harmful"], 1)
        self.assertEqual(report["beneficial"], 1)
        self.assertEqual(report["neutral"], 1)
        self.assertEqual(report["unscored"], 0)
        self.assertAlmostEqual(report["mean_routed_regret"], 0.0)

    def test_missing_oracle_pair_widens_bounds_instead_of_scoring_zero(self):
        values = {
            ("a", 0): ["yes", "no"],
            # (a, 1) intentionally absent; it could fix example 2.
            ("b", 0): ["yes", "no"],
            ("b", 1): ["yes", "no"],
            ("c", 0): ["cat", "cat"],
            ("c", 1): ["cat", "cat"],
            ("c", 2): ["cat", "dog"],
        }
        report = decoded_oracle_report(
            self.tasks,
            self._scored(values),
            lambda _task_idx, T: range(T),
            self.references,
        )
        self.assertFalse(report["complete"])
        self.assertLess(report["AP_lower"], report["AP_upper"])
        self.assertIn(
            {"task": "a", "expert_idx": 1},
            [
                {"task": row["task"], "expert_idx": row["expert_idx"]}
                for row in report["missing_prediction_pairs"]
            ],
        )

    def test_route_vs_own_oracle_recovers_only_positive_regret(self):
        decisions = {"a": [1, 0], "b": [0, 1], "c": [2, 1]}
        values = {
            ("a", 0): ["yes", "yes"],
            ("a", 1): ["no", "yes"],
            ("b", 1): ["no", "no"],
            ("b", 0): ["yes", "no"],
            ("c", 2): ["cat", "dog"],
            ("c", 1): ["cat", "dog"],
        }
        scored = self._scored(values)
        oracle = route_vs_own_oracle_report(
            self.tasks, decisions, scored, self.references
        )
        self.assertTrue(oracle["complete"])
        # a gains 50 points; b/c gain zero, so macro AP gains 16.6667.
        routed_ap = np.mean([50.0, 100.0, 100.0])
        self.assertAlmostEqual(oracle["AP_exact"] - routed_ap, 100.0 / 6.0)

    def test_gate_pass_fail_and_incomplete_are_bound_driven(self):
        full = {"complete": True, "AP_lower": 82.0, "AP_upper": 82.0}
        prefix = {"complete": True, "AP_lower": 81.8, "AP_upper": 81.8}
        passed = decide_oracle_gate(
            {"lower": 81.6, "upper": 81.6},
            {"complete": True, "AP_lower": 81.8, "AP_upper": 81.8},
            prefix,
            full,
            threshold=0.10,
        )
        self.assertEqual(passed["status"], "PASS_ROUTE_VS_OWN_HEADROOM")

        failed = decide_oracle_gate(
            {"lower": 81.6, "upper": 81.6},
            {"complete": True, "AP_lower": 81.65, "AP_upper": 81.65},
            {"complete": True, "AP_lower": 81.65, "AP_upper": 81.65},
            {"complete": True, "AP_lower": 81.65, "AP_upper": 81.65},
            threshold=0.10,
        )
        self.assertEqual(failed["status"], "FAIL_NO_DECODED_HEADROOM")

        incomplete = decide_oracle_gate(
            {"lower": 81.5, "upper": 81.7},
            {"complete": False, "AP_lower": 81.6, "AP_upper": 82.0},
            {"complete": False, "AP_lower": 81.6, "AP_upper": 82.0},
            {"complete": False, "AP_lower": 81.7, "AP_upper": 82.2},
            threshold=0.10,
        )
        self.assertEqual(incomplete["status"], "INCOMPLETE_NEEDS_CACHE_TOPUP")


if __name__ == "__main__":
    unittest.main()
