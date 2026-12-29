from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from pinned_rescore import compare_scored_event_files


ROOT = Path(__file__).resolve().parents[1]


def _payload(events, eligible=True):
    return {
        "task_order": ["a", "b"],
        "n_per_task": {"a": 1, "b": 1},
        "metadata": {
            "routing_invariant_to_source": True,
            "pair_eligibility_invariant_to_source": True,
        },
        "pair_eligibility": [{"u": "a", "t": "b", "eligible": eligible}],
        "events": events,
    }


def _event(u, t, direction, cost):
    return {
        "event_id": f"{u}-{t}", "true_task": u, "routed_task": t,
        "sample_idx": 0, "direction": direction, "C_delta": cost,
        "dr_pair_eligible": u == "a" and t == "b",
    }


class PinnedComparatorTest(unittest.TestCase):
    def _write_pair(self, root, reference, control):
        ref = Path(root) / "reference.json"
        ctl = Path(root) / "control.json"
        ref.write_text(json.dumps(reference))
        ctl.write_text(json.dumps(control))
        return ref, ctl

    def test_arbitrary_full_control_comparison_uses_exact_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref, ctl = self._write_pair(
                tmp,
                _payload([_event("a", "b", "lower", 2.0)]),
                _payload([_event("a", "b", "lower", 4.0)]),
            )
            result = compare_scored_event_files(ref, ctl, "Full", "Ungated-KD")
        self.assertEqual(result["control_label"], "Ungated-KD")
        self.assertTrue(result["exact_pair_eligibility"])
        self.assertEqual(result["eligible_lower_paired"]["reference"]["N"], 1)
        self.assertAlmostEqual(result["lower_paired"]["rho"], 0.5)
        self.assertAlmostEqual(
            result["lower_paired"]["paired_delta"]["mean"], -2.0
        )

    def test_zero_lower_events_returns_null_summary_instead_of_crashing(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref, ctl = self._write_pair(
                tmp,
                _payload([_event("b", "a", "upper", 1.0)]),
                _payload([_event("b", "a", "upper", 2.0)]),
            )
            result = compare_scored_event_files(ref, ctl, "Full", "Off")
        self.assertEqual(result["lower_paired"]["reference"]["N"], 0)
        self.assertIsNone(result["lower_paired"]["reference"]["mean"])
        self.assertIsNone(result["lower_paired"]["rho"])

    def test_identity_or_pair_mismatch_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref, ctl = self._write_pair(
                tmp,
                _payload([_event("a", "b", "lower", 1.0)], eligible=True),
                _payload([_event("a", "b", "lower", 1.0)], eligible=False),
            )
            with self.assertRaisesRegex(ValueError, "pair eligibility"):
                compare_scored_event_files(ref, ctl, "Full", "Off")

    def test_cli_comparison_does_not_require_model_arguments(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref, ctl = self._write_pair(
                tmp,
                _payload([_event("a", "b", "lower", 1.0)]),
                _payload([_event("a", "b", "lower", 2.0)]),
            )
            out = Path(tmp) / "paired.json"
            result = subprocess.run(
                [sys.executable, str(ROOT / "entrypoints" / "pinned_rescore.py"),
                 "--reference-events", str(ref), "--control-events", str(ctl),
                 "--reference-label", "Full", "--control-label", "Off",
                 "--out", str(out)],
                cwd=ROOT, text=True, capture_output=True,
            )
            self.assertEqual(result.returncode, 0, msg=result.stdout + result.stderr)
            self.assertEqual(json.loads(out.read_text())["control_label"], "Off")
            self.assertIn("[pin-ready] ===== READY-TO-COPY =====", result.stdout)
            self.assertIn('"dr_eligible_lower"', result.stdout)
            self.assertIn('"rho": 0.5', result.stdout)


if __name__ == "__main__":
    unittest.main()
