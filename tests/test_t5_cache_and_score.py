from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.sigroute.evaluation.metrics_cl import _metric_key, _normalize_metric, _ready_record
from src.sigroute.evaluation.prediction_cache import (
    build_manifest,
    checkpoint_identity,
    examples_identity,
    manifests_match,
)


class PredictionCacheFingerprintTest(unittest.TestCase):
    def _checkpoint(self, root: Path, a: bytes = b"A", b: bytes = b"B") -> Path:
        root.mkdir(parents=True)
        (root / "lora_weights_A.pt").write_bytes(a)
        (root / "lora_weights_B.pt").write_bytes(b)
        return root

    def _manifest(self, checkpoint: Path, examples: list[dict]):
        return build_manifest(
            task_name="task_alpha",
            expert_idx=0,
            expert_checkpoint=checkpoint_identity(checkpoint),
            examples=examples_identity(examples),
            model={"model_name_or_path": "t5-large", "lora_r": 4},
            generation={"generation_max_length": 50, "num_beams": 1},
            expert_source=str(checkpoint),
        )

    def test_identical_content_matches_after_move(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            left = self._checkpoint(root / "left")
            right = self._checkpoint(root / "right")
            examples = [{"input": "x", "label": ["y"]}]
            a = self._manifest(left, examples)
            b = self._manifest(right, examples)
            self.assertTrue(manifests_match(a, b))
            self.assertEqual(a["fingerprint"], b["fingerprint"])

    def test_checkpoint_or_ordered_examples_change_fingerprint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = self._checkpoint(root / "checkpoint")
            examples = [{"id": 1}, {"id": 2}]
            baseline = self._manifest(checkpoint, examples)
            changed_order = self._manifest(checkpoint, list(reversed(examples)))
            self.assertFalse(manifests_match(baseline, changed_order))
            (checkpoint / "lora_weights_B.pt").write_bytes(b"changed")
            changed_checkpoint = self._manifest(checkpoint, examples)
            self.assertFalse(manifests_match(baseline, changed_checkpoint))


class ScoreMetricOverrideTest(unittest.TestCase):
    def test_default_name_inference_is_unchanged(self):
        self.assertEqual(
            _metric_key("my_superni_run", "task"),
            "predict_eval_rougeL_for_task",
        )
        self.assertEqual(
            _metric_key("my_long_run", "task"),
            "predict_exact_match_for_task",
        )

    def test_explicit_override_does_not_depend_on_run_name(self):
        self.assertEqual(
            _metric_key("opaque_name", "task", "eval_rougeL"),
            "predict_eval_rougeL_for_task",
        )
        self.assertEqual(
            _metric_key("contains_superni", "task", "eval_exact_match"),
            "predict_exact_match_for_task",
        )
        self.assertEqual(_normalize_metric("rougeL"), "eval_rougeL")

    def test_ready_record_uses_paper_metric_names(self):
        record = _ready_record(
            "run", "exact_match", {"Cl": 81.5, "Fgt": 0.2, "Fwt": 82.0, "Bwt": -0.1}
        )
        self.assertEqual(record["AP"], 81.5)
        self.assertEqual(record["FT"], 0.2)
        self.assertEqual(record["BWT"], -0.1)


if __name__ == "__main__":
    unittest.main()
