from __future__ import annotations

import importlib
import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from src.sigroute.expert._admissibility import should_initialize_training_topology
from src.sigroute.expert.directed_teacher import (
    DRConfig,
    DirectedReclaimController,
    directed_reclaim_effective_strength,
    directed_reclaim_term,
    dr_kl_token,
    kappa_from_token_logprobs,
    uniform_old_teacher_kd_term,
)


class _ScoreOnlyRouter:
    """Small router double: enough for controller assignment tests."""

    _stats = {}
    _graph = {}
    _expert_ids = []

    def route_debug(self, H):
        del H
        return {
            "anchor_logits": np.asarray(
                [[3.0, 1.0, 2.0], [0.0, 4.0, 1.0]], dtype=np.float64,
            ),
            "task_id_list": ["old0", "old1", "cur"],
        }


class DirectedReclaimControlTest(unittest.TestCase):
    @staticmethod
    def _load_t5_trainer_with_lightweight_dependencies():
        """Load only the trainer class without requiring transformers/T5.

        STUB AUDIT (wave 2A).  What this stub has to match is not where a symbol
        is DEFINED but what ``src/sigroute/trainer/seq2seq.py`` IMPORTS at module
        level.  Wave 2A deleted the ``src.adapters.t5_sepia_model`` re-export
        shim, so that file now imports the two real modules directly --
        ``src.sigroute.backbone.t5`` and ``src.sigroute.expert.bank`` -- and both
        are stubbed below.  ``set_routing_weights`` is the only symbol the
        trainer reaches at import time; the backbone stub is empty because
        nothing on this path calls into it, but it must exist or importing the
        trainer pulls in ``transformers``/``T5`` and the "lightweight" premise is
        gone.

        The set below is machine-checked against the trainer's real imports by
        ``tests/test_expert_split_pins.py``
        (``test_t5_trainer_module_imports_are_all_stubbed_by_the_dr_test``), so a
        future rewire that this stub stops covering is a red build rather than a
        test that passes for the wrong reason.
        """
        transformers = types.ModuleType("transformers")
        transformers.Seq2SeqTrainer = type("Seq2SeqTrainer", (), {})
        transformers.TrainerCallback = type("TrainerCallback", (), {})
        expert_bank = types.ModuleType("src.sigroute.expert.bank")
        expert_bank.set_routing_weights = lambda *args, **kwargs: None
        backbone = types.ModuleType("src.sigroute.backbone.t5")
        path = Path(__file__).resolve().parents[1] / "src/sigroute/trainer/seq2seq.py"
        spec = importlib.util.spec_from_file_location("_t5_sepia_trainer_dr_test", path)
        module = importlib.util.module_from_spec(spec)
        # `import a.b.c as x` resolves the last step with getattr on the PARENT
        # package first and only falls back to sys.modules.  Another test in the
        # same session may already have imported the real submodule, which sets
        # that attribute -- so patching sys.modules alone would hand back the real
        # module and the stub would quietly do nothing.  Patch both.
        backbone_pkg = importlib.import_module("src.sigroute.backbone")
        expert_pkg = importlib.import_module("src.sigroute.expert")
        with mock.patch.object(backbone_pkg, "t5", backbone, create=True), \
                mock.patch.object(expert_pkg, "bank", expert_bank, create=True), \
                mock.patch.dict(
                    sys.modules,
                    {
                        "transformers": transformers,
                        "src.sigroute.backbone.t5": backbone,
                        "src.sigroute.expert.bank": expert_bank,
                    },
                ):
            spec.loader.exec_module(module)
        return module

    def test_topology_initialization_is_training_only_but_dr_independent_of_geo(self):
        self.assertTrue(should_initialize_training_topology(True, True, False))
        self.assertTrue(should_initialize_training_topology(True, False, True))
        self.assertFalse(should_initialize_training_topology(True, False, False))
        self.assertFalse(should_initialize_training_topology(False, True, True))

    def test_default_control_is_original_gated_path(self):
        self.assertEqual(DRConfig().control, "gated")

    def test_ungated_assignment_uses_top_scoring_old_expert(self):
        ctrl = DirectedReclaimController(
            _ScoreOnlyRouter(),
            ["old0", "old1", "cur"],
            2,
            DRConfig(tau_g=0.8, log=False),
        )
        H = np.zeros((2, 3), dtype=np.float32)

        # With no graph edges the original pair gate remains closed.
        gated_slot, gated_prox = ctrl.assign_teacher(H)
        np.testing.assert_array_equal(gated_slot, np.asarray([-1, -1]))
        np.testing.assert_array_equal(gated_prox, np.zeros(2, dtype=np.float32))

        slot, prox = ctrl.assign_teacher_ungated(H)
        np.testing.assert_array_equal(slot, np.asarray([0, 1]))
        expected = 1.0 / (1.0 + np.exp(-np.asarray([1.0, 3.0])))
        np.testing.assert_allclose(prox, expected.astype(np.float32), rtol=1e-6)

    def test_effective_strength_matches_original_dr_coefficient(self):
        torch.manual_seed(7)
        student = torch.randn(3, 2, 5)
        teacher = torch.randn(3, 2, 5)
        mask = torch.tensor([[1, 1], [1, 0], [1, 1]], dtype=torch.bool)
        gold_ids = torch.tensor([[0, 2], [1, 0], [4, 3]])
        teacher_logp = torch.log_softmax(teacher, dim=-1)
        teacher_gold = teacher_logp.gather(-1, gold_ids.unsqueeze(-1)).squeeze(-1)
        gate = torch.tensor([1.0, 1.0, 0.0])
        b_prox = torch.tensor([0.25, 0.75, 0.9])
        cfg = DRConfig(eta=0.4)

        kappa = kappa_from_token_logprobs(teacher_gold, mask)
        kl = dr_kl_token(student, teacher, mask)
        # gate is [1, 1, 0]: batch size 3, two open gates. The two normalizations
        # therefore have to differ here, which is what makes this fixture able to
        # tell them apart at all.
        self.assertEqual(gate.numel(), 3)
        self.assertEqual(float(gate.sum()), 2.0)

        # Default: cfg.kl_norm == "gated", the self-normalized E-hat_B of the
        # appendix -- |G|^-1 sum over the samples at which the summand is
        # defined, matching the base loss, which divides by the realized weights
        # rather than by B. eta_DR is calibrated to this estimator.
        self.assertEqual(cfg.kl_norm, "gated")
        torch.testing.assert_close(
            directed_reclaim_effective_strength(teacher_gold, mask, gate, b_prox, cfg),
            (b_prox[:2] * kappa[:2]).sum() / 2.0,
        )
        torch.testing.assert_close(
            directed_reclaim_term(
                student, teacher, teacher_gold, mask, gate, b_prox, cfg,
            ),
            cfg.eta * (gate * b_prox * kappa * kl).sum() / 2.0,
        )

        # "batch" is the configuration option: a plain 1/B mean, so the
        # closed-gate sample enters the average as a zero. The strength helper
        # must follow the term, or the uniform-KD control it exists to match
        # stops matching.
        batch = DRConfig(eta=0.4, kl_norm="batch")
        torch.testing.assert_close(
            directed_reclaim_effective_strength(teacher_gold, mask, gate, b_prox, batch),
            (b_prox[:2] * kappa[:2]).sum() / 3.0,
        )
        torch.testing.assert_close(
            directed_reclaim_term(
                student, teacher, teacher_gold, mask, gate, b_prox, batch,
            ),
            batch.eta * (gate * b_prox * kappa * kl).sum() / 3.0,
        )

        # The two differ by exactly |G|/B, so "batch" is not reachable from the
        # default by any fixed eta once the open-gate count varies across batches.
        torch.testing.assert_close(
            directed_reclaim_term(
                student, teacher, teacher_gold, mask, gate, b_prox, cfg,
            ) * 2.0 / 3.0,
            directed_reclaim_term(
                student, teacher, teacher_gold, mask, gate, b_prox, batch,
            ),
        )

        with self.assertRaises(ValueError):
            directed_reclaim_term(
                student, teacher, teacher_gold, mask, gate, b_prox,
                DRConfig(eta=0.4, kl_norm="per_sample"),
            )

    def test_uniform_kd_uses_one_detached_strength_for_every_sample(self):
        # Repeated rows give every sample the same KL.  Scalar strength matching
        # must therefore make selective DR and uniform KD exactly coincide.
        student_row = torch.tensor([[[1.0, -0.5, 0.25]]])
        teacher_row = torch.tensor([[[-0.25, 0.75, 0.5]]])
        student = student_row.repeat(3, 2, 1)
        teacher = teacher_row.repeat(3, 2, 1)
        mask = torch.ones(3, 2, dtype=torch.bool)
        teacher_gold = torch.log_softmax(teacher, dim=-1)[..., 1]
        gate = torch.tensor([1.0, 1.0, 1.0])
        b_prox = torch.tensor([0.2, 0.5, 0.8])
        cfg = DRConfig(eta=0.5)

        strength = directed_reclaim_effective_strength(
            teacher_gold, mask, gate, b_prox, cfg,
        )
        selective = directed_reclaim_term(
            student, teacher, teacher_gold, mask, gate, b_prox, cfg,
        )
        uniform = uniform_old_teacher_kd_term(
            student, teacher, mask, strength, cfg,
        )
        torch.testing.assert_close(uniform, selective)

        differentiable_strength = strength.clone().requires_grad_(True)
        detached_loss = uniform_old_teacher_kd_term(
            student.requires_grad_(True), teacher, mask, differentiable_strength, cfg,
        )
        detached_loss.backward()
        self.assertIsNone(differentiable_strength.grad)

    def test_t5_ungated_control_wires_reference_strength_to_uniform_teacher(self):
        trainer_module = self._load_t5_trainer_with_lightweight_dependencies()
        reference_slot = np.asarray([0, 0], dtype=np.int64)
        control_slot = np.asarray([1, 0], dtype=np.int64)
        reference_b_prox = np.asarray([0.2, 0.8], dtype=np.float32)

        class Controller:
            any_active = True
            router = types.SimpleNamespace(deterministic_inference=True)

            def assign_teacher(self, _):
                return reference_slot.copy(), reference_b_prox.copy()

            def assign_teacher_ungated(self, _):
                return control_slot.copy(), np.ones(2, dtype=np.float32)

        reference_logits = torch.tensor(
            [[[0.1, 1.2, -0.5], [0.3, 0.7, -0.2]],
             [[1.0, -0.4, 0.2], [0.2, 0.5, -0.1]]],
            dtype=torch.float32,
        )
        control_logits = torch.tensor(
            [[[0.8, -0.2, 0.1], [0.4, 0.2, -0.3]],
             [[0.6, 0.1, -0.4], [-0.1, 0.9, 0.2]]],
            dtype=torch.float32,
        )
        calls = []

        class FakeTrainer:
            _dr_cfg = DRConfig(eta=0.5, control="ungated_kd")

            def _dr_teacher_logits_for_slots(self, model, inputs, slots, device):
                del model, inputs, device
                calls.append(slots.copy())
                return reference_logits if np.array_equal(slots, reference_slot) else control_logits

        labels = torch.tensor([[1, 1], [0, -100]], dtype=torch.long)
        student = torch.tensor(
            [[[0.5, 0.0, -0.5], [0.2, -0.1, 0.4]],
             [[-0.2, 0.3, 0.7], [0.1, 0.2, -0.4]]],
            dtype=torch.float32,
        )
        fake = FakeTrainer()
        actual = trainer_module.T5SepiaTrainer._ungated_kd_control_loss(
            fake,
            Controller(),
            object(),
            {},
            student,
            labels,
            np.zeros((2, 4), dtype=np.float32),
        )

        mask = labels.ne(-100)
        safe = labels.clamp_min(0)
        reference_gold = torch.log_softmax(reference_logits, dim=-1).gather(
            -1, safe.unsqueeze(-1),
        ).squeeze(-1)
        strength = directed_reclaim_effective_strength(
            reference_gold,
            mask,
            torch.ones(2),
            torch.from_numpy(reference_b_prox),
            fake._dr_cfg,
        )
        expected = uniform_old_teacher_kd_term(
            student, control_logits, mask, strength, fake._dr_cfg,
        )
        torch.testing.assert_close(actual, expected)
        self.assertEqual(len(calls), 2)
        np.testing.assert_array_equal(calls[0], reference_slot)
        np.testing.assert_array_equal(calls[1], control_slot)


if __name__ == "__main__":
    unittest.main()
