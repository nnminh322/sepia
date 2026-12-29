from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.sigroute.router.router import TBDPENRouter


class ConditionalRegretRouterTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(13)
        self.alpha = rng.normal(0.0, 0.7, size=(40, 6)).astype(np.float32)
        self.beta = rng.normal(1.5, 0.7, size=(40, 6)).astype(np.float32)
        self.query = np.concatenate([self.alpha[:8], self.beta[:8]], axis=0)

    def _router(self, objective="full", epochs=8):
        return TBDPENRouter(
            d=6,
            K=2,
            til_degradation=False,
            router_mode="tilt",
            tilt_objective=objective,
            tilt_epochs=epochs,
            tilt_lr=1e-2,
            tilt_tau=1.0,
            tilt_lambda=1.0,
            deterministic_inference=True,
            partition_seed=19,
            device="cpu",
        )

    def test_zero_initialized_tilt_is_exact_statistical_router(self):
        statistical = TBDPENRouter(
            d=6,
            K=2,
            til_degradation=False,
            router_mode="score",
            deterministic_inference=True,
            partition_seed=19,
            device="cpu",
        )
        tilted = self._router()
        for task, values in (("alpha", self.alpha), ("beta", self.beta)):
            statistical.add_task(task, values)
            tilted.add_task(task, values)
        stat_ids, stat_post = statistical.route(self.query)
        tilt_ids, tilt_post = tilted.route(self.query)
        np.testing.assert_array_equal(tilt_ids, stat_ids)
        np.testing.assert_array_equal(tilt_post, stat_post)

    def test_fitting_new_head_keeps_old_head_bitwise_frozen(self):
        router = self._router()
        router.add_task("alpha", self.alpha)
        first_losses = np.zeros((12, 1), dtype=np.float32)
        router.optimize_tilt(self.alpha[:12], first_losses, "alpha", stability_samples_per_task=4)
        old_state = {
            key: value.detach().clone()
            for key, value in router.tilt_heads[0].state_dict().items()
        }
        router.add_task("beta", self.beta)
        losses = np.ones((12, 2), dtype=np.float32)
        losses[:, 1] = 0.0
        metrics = router.optimize_tilt(
            self.beta[:12], losses, "beta", stability_samples_per_task=8
        )
        self.assertTrue(metrics["old_heads_bitwise_unchanged"])
        for key, value in old_state.items():
            self.assertTrue(torch.equal(value, router.tilt_heads[0].state_dict()[key]))

    def test_adding_new_node_keeps_every_old_logit_exactly_fixed(self):
        router = self._router()
        router.add_task("alpha", self.alpha)
        router.optimize_tilt(
            self.alpha[:12], np.zeros((12, 1), dtype=np.float32), "alpha",
            stability_samples_per_task=4,
        )
        query = torch.from_numpy(self.query)
        with torch.no_grad():
            old_logit = router._anchor_logits(query)[0][:, 0].clone()
        router.add_task("beta", self.beta)
        with torch.no_grad():
            expanded_old_logit = router._anchor_logits(query)[0][:, 0]
        torch.testing.assert_close(expanded_old_logit, old_logit, rtol=0.0, atol=0.0)

    def test_graph_state_is_not_a_tilt_input(self):
        router = self._router()
        for task, values in (("alpha", self.alpha), ("beta", self.beta)):
            router.add_task(task, values)
        before = router.route(self.query)[1]
        router._graph = {key: [] for key in router._graph}
        router._topology_summary = {key: (999.0, 999.0, 999.0) for key in router._graph}
        after = router.route(self.query)[1]
        np.testing.assert_array_equal(after, before)

    def test_versioned_save_load_round_trip_and_legacy_still_loads(self):
        router = self._router()
        for task, values in (("alpha", self.alpha), ("beta", self.beta)):
            router.add_task(task, values)
        losses = np.ones((10, 2), dtype=np.float32)
        losses[:, 1] = 0.0
        router.optimize_tilt(self.beta[:10], losses, "beta", stability_samples_per_task=4)
        with tempfile.TemporaryDirectory() as tmp:
            router.save(tmp)
            payload = torch.load(Path(tmp) / "tbdpen_energy.pt", map_location="cpu", weights_only=True)
            self.assertEqual(payload["format_version"], 2)
            loaded = TBDPENRouter(d=6, device="cpu", deterministic_inference=True)
            loaded.load(tmp)
            np.testing.assert_array_equal(loaded.route(self.query)[1], router.route(self.query)[1])
            self.assertEqual(loaded.tilt_objective, "full")
            self.assertEqual(len(loaded.tilt_heads), 2)

        legacy = TBDPENRouter(
            d=6, K=1, til_degradation=False, router_mode="score", device="cpu"
        )
        legacy.add_task("alpha", self.alpha)
        with tempfile.TemporaryDirectory() as tmp:
            legacy.save(tmp)
            loaded = TBDPENRouter(d=6, device="cpu")
            loaded.load(tmp)
            np.testing.assert_array_equal(loaded.route(self.query)[1], legacy.route(self.query)[1])

    def test_zero_mass_teacher_kl_equals_capture_penalty(self):
        old_logits = torch.tensor([[0.4, -0.2]], dtype=torch.float64)
        new_logit = torch.tensor([[0.7]], dtype=torch.float64)
        old_teacher = torch.softmax(old_logits, dim=-1)
        student = torch.softmax(torch.cat([old_logits, new_logit], dim=-1), dim=-1)
        explicit_kl = (
            old_teacher * (torch.log(old_teacher) - torch.log(student[:, :2]))
        ).sum(dim=-1)
        capture = -torch.log1p(-student[:, 2])
        torch.testing.assert_close(explicit_kl, capture)

    def test_pairwise_risk_gradient_identity(self):
        logits = torch.tensor([[0.3, -0.1, 0.7]], dtype=torch.float64, requires_grad=True)
        losses = torch.tensor([[0.8, 0.2, 0.5]], dtype=torch.float64)
        post = torch.softmax(logits, dim=-1)
        risk = (post * losses).sum()
        gradient = torch.autograd.grad(risk, logits)[0]
        expected = torch.zeros_like(gradient)
        for u in range(3):
            for v in range(u + 1, 3):
                flux = post[:, u] * post[:, v] * (losses[:, u] - losses[:, v])
                expected[:, u] += flux
                expected[:, v] -= flux
        torch.testing.assert_close(gradient, expected)


if __name__ == "__main__":
    unittest.main()
