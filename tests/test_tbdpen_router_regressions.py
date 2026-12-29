from __future__ import annotations

import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.sigroute.router.legacy_sepia import SEPIARouter
from src.sigroute.router.router import (
    VARIANCE_FLOOR,
    BayesianPrototypeComponent,
    BayesianPrototypeStatistics,
    TBDPENRouter,
    _shrink_diag_np,
)


class TBDPENRouterRegressionTest(unittest.TestCase):
    def test_legacy_sepia_rejects_tbdpen_only_shrinkage(self):
        with self.assertRaisesRegex(ValueError, "TBDPENRouter-only"):
            SEPIARouter(d=4, shrinkage="ss_diag", device="cpu")

    @staticmethod
    def _fit_two_task_router(*, score_dist: str, router_mode: str) -> TBDPENRouter:
        rng = np.random.default_rng(123)
        task_a = rng.normal(0.0, 0.25, size=(6, 4)).astype(np.float32)
        task_b = rng.normal(2.0, 0.8, size=(30, 4)).astype(np.float32)
        router = TBDPENRouter(
            d=4,
            K=1,
            til_degradation=False,
            score_dist=score_dist,
            router_mode=router_mode,
            deterministic_inference=True,
            device="cpu",
        )
        router.add_task("a", task_a)
        router.add_task("b", task_b)
        return router

    def test_route_is_deterministic_and_restores_training_mode(self):
        router = self._fit_two_task_router(score_dist="student_t", router_mode="full")
        # The residual starts at zero. Make it non-zero so this test exercises the
        # scorer's Dropout layers rather than only the deterministic Bayes score.
        with torch.no_grad():
            router.energy_scorer.mlp[-1].weight.fill_(0.1)

        probes = np.random.default_rng(7).normal(0.5, 1.0, size=(16, 4)).astype(np.float32)
        router.train()
        rng_before = torch.random.get_rng_state().clone()

        pred_1, post_1 = router.route(probes)
        debug_1 = router.route_debug(probes)
        pred_2, post_2 = router.route(probes)
        debug_2 = router.route_debug(probes)

        np.testing.assert_array_equal(pred_1, pred_2)
        np.testing.assert_array_equal(post_1, post_2)
        np.testing.assert_array_equal(debug_1["final_logits"], debug_2["final_logits"])
        self.assertTrue(torch.equal(rng_before, torch.random.get_rng_state()))
        self.assertTrue(router.training, "route() must restore the caller's training mode")

    def test_score_distribution_is_isolated_per_router_instance(self):
        probes = np.array(
            [[-1.5] * 4, [0.5] * 4, [1.2] * 4, [4.0] * 4],
            dtype=np.float32,
        )
        student = self._fit_two_task_router(score_dist="student_t", router_mode="score")
        student_before = student.route(probes)[1]

        gaussian = self._fit_two_task_router(score_dist="gaussian", router_mode="score")
        gaussian_before = gaussian.route(probes)[1]
        student_after = student.route(probes)[1]

        np.testing.assert_array_equal(student_before, student_after)
        self.assertFalse(np.allclose(student_before, gaussian_before))

        # Constructing another Student-t router must not mutate the Gaussian one.
        self._fit_two_task_router(score_dist="student_t", router_mode="score")
        gaussian_after = gaussian.route(probes)[1]
        np.testing.assert_array_equal(gaussian_before, gaussian_after)

    def test_deterministic_route_is_opt_in_for_backward_compatibility(self):
        router = TBDPENRouter(d=4, deterministic_inference=False, device="cpu")
        self.assertFalse(router.deterministic_inference)
        self.assertEqual(router.partition_mode, "kmeans")
        self.assertEqual(router.partition_seed, 42)

    def test_partition_seed_also_seeds_router_sampling_rng(self):
        first = TBDPENRouter(d=4, partition_seed=19, device="cpu")
        repeated = TBDPENRouter(d=4, partition_seed=19, device="cpu")
        changed = TBDPENRouter(d=4, partition_seed=20, device="cpu")
        first_draw = first.rng.standard_normal(8)
        np.testing.assert_array_equal(first_draw, repeated.rng.standard_normal(8))
        self.assertFalse(np.array_equal(first_draw, changed.rng.standard_normal(8)))

    def test_random_balanced_partition_is_opt_in_balanced_and_serialized(self):
        train = np.arange(27 * 4, dtype=np.float32).reshape(27, 4)

        def fit(seed: int) -> TBDPENRouter:
            router = TBDPENRouter(
                d=4,
                K=5,
                til_degradation=False,
                partition_mode="random_balanced",
                partition_seed=seed,
                router_mode="score",
                deterministic_inference=True,
                device="cpu",
            )
            router.add_task("task", train)
            return router

        first = fit(19)
        repeated = fit(19)
        changed = fit(20)
        first_components = first.signatures["task"].components
        repeated_components = repeated.signatures["task"].components
        changed_components = changed.signatures["task"].components
        self.assertEqual(sorted(component.n for component in first_components), [5, 5, 5, 6, 6])
        for left, right in zip(first_components, repeated_components):
            np.testing.assert_array_equal(left.mu, right.mu)
        self.assertTrue(
            any(
                not np.array_equal(left.mu, right.mu)
                for left, right in zip(first_components, changed_components)
            )
        )

        with tempfile.TemporaryDirectory() as tmp:
            first.save(tmp)
            restored = TBDPENRouter(d=4, device="cpu")
            restored.load(tmp)
        self.assertEqual(restored.partition_mode, "random_balanced")
        self.assertEqual(restored.partition_seed, 19)
        self.assertEqual(restored.summary()["partition_mode"], "random_balanced")

    def test_partition_seed_is_forwarded_to_default_kmeans(self):
        samples = np.arange(10 * 3, dtype=np.float64).reshape(10, 3)
        labels = np.repeat(np.arange(2), 5)
        # Đợt 6: the guard and its consumer moved together to
        # src/sigroute/router/router.py; that is where BayesianPrototypeStatistics
        # .fit resolves the name, so that is the only correct patch target.
        # tests/test_signature_split_pins.py pins the two to the same module.
        with patch("src.sigroute.router.router.KMeans") as kmeans:
            kmeans.return_value.fit_predict.return_value = labels
            stats = BayesianPrototypeStatistics(
                task_id="task",
                til_degradation=False,
            )
            stats.fit(samples, K=2, partition_mode="kmeans", partition_seed=19)
        kmeans.assert_called_once_with(n_clusters=2, random_state=19, n_init=10)

    def test_ss_diag_matches_target_corrected_analytic_intensity(self):
        samples = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 2.0, 1.0],
                [2.0, 0.0, 4.0],
                [3.0, 2.0, 9.0],
            ],
            dtype=np.float64,
        )
        raw_var = samples.var(axis=0, ddof=1)
        shrunk, intensity = _shrink_diag_np(
            raw_var,
            len(samples),
            "ss_diag",
            samples=samples,
        )

        self.assertAlmostEqual(intensity, 0.31768467104156145, places=14)
        target = raw_var.mean()
        expected = (1.0 - intensity) * raw_var + intensity * target
        np.testing.assert_allclose(shrunk, expected, rtol=1e-14, atol=1e-14)
        self.assertTrue(np.all(shrunk >= VARIANCE_FLOOR))

        # A common rescaling multiplies numerator and denominator by the same
        # fourth-power factor, so it must not change the analytic intensity.
        scaled_samples = samples * 1e-8
        _, scaled_intensity = _shrink_diag_np(
            scaled_samples.var(axis=0, ddof=1),
            len(scaled_samples),
            "ss_diag",
            samples=scaled_samples,
        )
        self.assertAlmostEqual(scaled_intensity, intensity, places=14)

    def test_ss_diag_low_sample_fallback_and_post_shrink_floor(self):
        samples = np.array([[0.0, 0.0], [0.0, 2.0]], dtype=np.float64)
        raw_var = samples.var(axis=0, ddof=1)
        shrunk, intensity = _shrink_diag_np(
            raw_var,
            len(samples),
            "ss_diag",
            samples=samples,
        )
        self.assertEqual(intensity, 1.0)
        # The zero-variance coordinate receives the common target before the
        # floor; flooring first would leave it near zero.
        np.testing.assert_allclose(shrunk, np.array([1.0, 1.0]))

        singleton, singleton_intensity = _shrink_diag_np(
            np.zeros(2),
            1,
            "ss_diag",
            samples=np.zeros((1, 2)),
        )
        self.assertEqual(singleton_intensity, 1.0)
        np.testing.assert_array_equal(singleton, np.full(2, VARIANCE_FLOOR))

    def test_ss_diag_checkpoint_round_trip_preserves_fitted_statistics(self):
        rng = np.random.default_rng(19)
        train = rng.normal(size=(24, 4)).astype(np.float32)
        probes = rng.normal(size=(8, 4)).astype(np.float32)
        router = TBDPENRouter(
            d=4,
            K=2,
            shrinkage="ss_diag",
            til_degradation=False,
            router_mode="score",
            deterministic_inference=True,
            device="cpu",
        )
        router.add_task("task", train)
        before = [
            (component.delta, component.var_shrunk.copy())
            for component in router.signatures["task"].components
        ]
        pred_before, post_before = router.route(probes)

        with tempfile.TemporaryDirectory() as tmp:
            router.save(tmp)
            restored = TBDPENRouter(d=4, device="cpu", deterministic_inference=True)
            restored.load(tmp)

        after = [
            (component.delta, component.var_shrunk.copy())
            for component in restored.signatures["task"].components
        ]
        self.assertEqual(len(before), len(after))
        for (delta_before, var_before), (delta_after, var_after) in zip(before, after):
            self.assertEqual(delta_before, delta_after)
            np.testing.assert_array_equal(var_before, var_after)
        pred_after, post_after = restored.route(probes)
        np.testing.assert_array_equal(pred_before, pred_after)
        np.testing.assert_array_equal(post_before, post_after)

    def test_legacy_ridge_loads_but_incomplete_ss_diag_fails(self):
        legacy = {
            "mu": np.zeros(2),
            "var": np.array([1.0, 4.0]),
            "n": 5,
            "pi": 1.0,
            "component_id": 0,
            "shrinkage": "ridge",
        }
        component = BayesianPrototypeComponent.from_dict(legacy)
        self.assertAlmostEqual(component.delta, 2.0 / 7.0)

        incomplete = dict(legacy, shrinkage="ss_diag")
        with self.assertRaisesRegex(ValueError, "requires component samples"):
            BayesianPrototypeComponent.from_dict(incomplete)


if __name__ == "__main__":
    unittest.main()
