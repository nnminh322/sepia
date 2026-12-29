import json
import tempfile
import unittest
from pathlib import Path

from src.sigroute.evaluation.summarize_seed_results import summarize


class SummarizeSeedResultsTests(unittest.TestCase):
    def _write(self, root: Path, name: str, payload: dict) -> Path:
        path = root / name / "final_results.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def test_t5_mean_and_sample_std(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = [
                self._write(
                    root,
                    "run_s42",
                    {"completed": True, "AP": 80, "FT": 2, "FWT": 1, "BWT": -2},
                ),
                self._write(
                    root,
                    "run_s43",
                    {"completed": True, "AP": 82, "FT": 4, "FWT": 3, "BWT": -4},
                ),
            ]
            result = summarize(paths)
            self.assertEqual(result["seeds"], [42, 43])
            self.assertEqual(result["metrics"]["AP"]["mean"], 81)
            self.assertAlmostEqual(result["metrics"]["AP"]["std"], 2 ** 0.5)

    def test_superni_op_is_reported_as_ap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = [
                self._write(
                    root,
                    "llama_s7",
                    {"completed": True, "OP": 75, "FT": 1, "BWT": -1},
                )
            ]
            result = summarize(paths)
            self.assertEqual(result["benchmark"], "SuperNI")
            self.assertEqual(result["metrics"]["AP"]["values"], [75.0])

    def test_incomplete_run_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = self._write(
                root,
                "run_s42",
                {"completed": False, "AP": 80, "FT": 2, "FWT": 1, "BWT": -2},
            )
            with self.assertRaisesRegex(ValueError, "not marked completed"):
                summarize([path])


if __name__ == "__main__":
    unittest.main()
