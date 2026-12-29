from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from analysis.directional_risk import (
    _nearest_cosine_distances,
    _reconstruct_pretraining_router,
    build_events,
    analyze_pair_eligibility_and_proxy_distance,
    event_set_hash,
    load_pinned_events,
    mean_ci95,
    routed_from_events,
    routing_assignments_hash,
    summarize_proxy_distance_rows,
)


class DirectionalRiskEventTest(unittest.TestCase):
    def setUp(self):
        self.tasks = ["a", "b", "c"]
        self.routed = {
            "a": np.array(["a", "b", "c"], dtype=object),
            "b": np.array(["b", "a"], dtype=object),
            "c": np.array(["c"], dtype=object),
        }
        self.counts = {task: len(values) for task, values in self.routed.items()}

    def test_sparse_events_reconstruct_complete_routing_and_stable_hash(self):
        events = build_events(self.routed, self.tasks)
        restored = routed_from_events(events, self.tasks, self.counts)
        self.assertEqual(
            routing_assignments_hash(restored, self.tasks),
            routing_assignments_hash(self.routed, self.tasks),
        )
        self.assertEqual(event_set_hash(events), event_set_hash(list(reversed(events))))
        self.assertEqual(len({event["event_id"] for event in events}), len(events))

    def test_loader_rejects_duplicate_or_misaligned_pinned_events(self):
        events = build_events(self.routed, self.tasks)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "events.json"
            path.write_text(json.dumps({
                "task_order": self.tasks,
                "n_per_task": self.counts,
                "events": events + [events[0]],
            }))
            with self.assertRaisesRegex(ValueError, "duplicate pinned event"):
                load_pinned_events(str(path), expected_task_order=self.tasks)

            path.write_text(json.dumps({
                "task_order": self.tasks,
                "n_per_task": self.counts,
                "events": events,
            }))
            with self.assertRaisesRegex(ValueError, "sample counts"):
                load_pinned_events(
                    str(path), self.tasks, {**self.counts, "a": self.counts["a"] + 1}
                )

    def test_ci_and_cosine_distance_helpers(self):
        stats = mean_ci95([1.0, 2.0, 3.0])
        self.assertEqual(stats["N"], 3)
        self.assertAlmostEqual(stats["mean"], 2.0)
        self.assertIsNotNone(stats["ci95"])

        query = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        refs = np.array([[1.0, 0.0], [-1.0, 0.0]], dtype=np.float32)
        np.testing.assert_allclose(_nearest_cosine_distances(query, refs), [0.0, 1.0])

    def test_proxy_summary_is_weighted_by_actual_misroutes(self):
        summary = summarize_proxy_distance_rows([
            {
                "N_actual_misroutes": 1,
                "N_competitive_proxy": 2,
                "nearest_proxy_cosine_distance": {"mean": 0.1},
                "nearest_random_matched_cosine_distance": {"mean": 0.5},
            },
            {
                "N_actual_misroutes": 3,
                "N_competitive_proxy": 4,
                "nearest_proxy_cosine_distance": {"mean": 0.3},
                "nearest_random_matched_cosine_distance": {"mean": 0.7},
            },
        ])
        self.assertEqual(summary["actual_misroutes_scored"], 4)
        self.assertEqual(summary["competitive_proxy_examples"], 6)
        self.assertAlmostEqual(summary["nearest_proxy_cosine_mean_weighted"], 0.25)
        self.assertAlmostEqual(summary["nearest_random_cosine_mean_weighted"], 0.65)
        self.assertAlmostEqual(summary["delta_proxy_minus_random"], -0.4)
        self.assertTrue(summary["proxy_closer_than_random"])

    def test_pair_exact_proxy_diagnostic_is_opt_in_and_size_matched(self):
        class FakeController:
            def __init__(self, *_args, **_kwargs):
                self.overlap = {"a": 0.9}
                self.active = {"a": True}

            def assign_teacher(self, embeddings):
                return np.array([0, -1]), np.array([0.9, 0.0], dtype=np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            emb = Path(tmp) / "emb"
            for task in ("a", "b"):
                (emb / task).mkdir(parents=True)
            np.savez_compressed(
                emb / "a" / "test.npz",
                embeddings=np.array([[1.0, 0.0]], dtype=np.float32),
            )
            np.savez_compressed(
                emb / "b" / "train.npz",
                embeddings=np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
            )
            event = {
                "true_task": "a", "routed_task": "b", "sample_idx": 0,
                "u_idx": 0, "t_idx": 1, "direction": "lower", "event_id": "x",
            }
            with (
                patch("analysis.directional_risk._reconstruct_pretraining_router"),
                patch(
                    "analysis.directional_risk.DirectedReclaimController",
                    FakeController,
                ),
            ):
                pairs, proxy = analyze_pair_eligibility_and_proxy_distance(
                    str(Path(tmp) / "run"), str(emb), ["a", "b"], [event],
                    d=2, device="cpu", tau_g=0.8, proxy_distance=True,
                    competitive_threshold=0.5,
                )
        self.assertTrue(pairs[0]["eligible"])
        self.assertEqual(proxy[0]["N_competitive_proxy"], 1)
        self.assertAlmostEqual(proxy[0]["nearest_proxy_cosine_distance"]["mean"], 0.0)
        self.assertIn("mean_distance_delta_proxy_minus_random", proxy[0])

    def test_pretraining_router_uses_previous_round_then_adds_current_signature(self):
        class FakeRouter:
            def __init__(self):
                self.signatures = {"a": object()}
                self.added = None

            def add_task(self, task, embeddings):
                self.added = (task, embeddings.copy())
                self.signatures[task] = object()

        previous = FakeRouter()
        current = np.array([[1.0, 2.0]], dtype=np.float32)
        with patch(
            "analysis.directional_risk._load_round_router",
            return_value=previous,
        ) as load:
            rebuilt = _reconstruct_pretraining_router(
                "run", ["a", "b"], round_idx=1, d=2, device="cpu",
                h_current=current,
            )
        load.assert_called_once_with("run", ["a", "b"], 0, 2, "cpu")
        self.assertIs(rebuilt, previous)
        self.assertEqual(previous.added[0], "b")
        np.testing.assert_array_equal(previous.added[1], current)


if __name__ == "__main__":
    unittest.main()
