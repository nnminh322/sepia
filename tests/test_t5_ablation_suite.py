from __future__ import annotations

import json
import hashlib
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.sigroute.router.router import TBDPENRouter
from src.sigroute.ablation.router_build import _load_regret_cache
from src.sigroute.ablation.config import (
    ABLATION_ROWS,
    ORDERS,
    ROUTER_CONTROL_ROWS,
    ROUTER_PRESETS,
    REGRET_CACHE_PROTOCOL,
    SUPERNI_ORDERS,
    ablation_row,
    expert_environment,
    normalize_ablation,
    planned_run_names,
)
from run_t5_ablation_study import (
    _full_run_override,
    _load_ready_metrics,
    _protocol_environment,
    _router_ready_record,
    parser as suite_parser,
    run_order_evaluate,
    run_order_prepare,
)


class AblationRegistryTest(unittest.TestCase):
    def test_exact_seven_rows_and_orders(self):
        self.assertEqual(
            list(ABLATION_ROWS),
            [
                "no_c1",
                "no_c2",
                "no_c1_no_c2",
                "gaussian",
                "no_topology",
                "no_rarity",
                "no_boundary",
            ],
        )
        self.assertEqual(len(SUPERNI_ORDERS["superni_order1"]), 15)
        self.assertEqual(len(SUPERNI_ORDERS["superni_order2"]), 15)
        self.assertEqual(
            set(SUPERNI_ORDERS["superni_order1"]),
            set(SUPERNI_ORDERS["superni_order2"]),
        )

    def test_expert_ablation_isolation(self):
        full = expert_environment("full")
        ce = expert_environment("ce_only")
        no_rarity = expert_environment("no_rarity")
        no_boundary = expert_environment("no_boundary")

        self.assertEqual(ce["TBDPEN_T5_WEIGHT_STRENGTH"], "0")
        self.assertEqual(ce["TBDPEN_T5_LABEL_SMOOTHING"], "0")
        self.assertEqual(ce["TBDPEN_T5_GEO_LOSS"], "1")
        self.assertEqual(no_rarity["TBDPEN_T5_RARITY_GAMMA"], "0")
        self.assertEqual(no_rarity["TBDPEN_T5_BOUNDARY_LAMBDA"], full["TBDPEN_T5_BOUNDARY_LAMBDA"])
        self.assertEqual(no_boundary["TBDPEN_T5_BOUNDARY_LAMBDA"], "0")
        self.assertEqual(no_boundary["TBDPEN_T5_LABEL_SMOOTHING"], "0")
        # Expert-boundary removal must not disable router witnesses.
        self.assertEqual(no_boundary["TBDPEN_T5_N_BOUNDARY"], full["TBDPEN_T5_N_BOUNDARY"])
        self.assertEqual(no_boundary["TBDPEN_T5_ETA_BOUNDARY"], full["TBDPEN_T5_ETA_BOUNDARY"])
        changed = lambda variant: {
            key for key in full if variant[key] != full[key]
        }
        self.assertEqual(
            changed(ce),
            {"TBDPEN_T5_WEIGHT_STRENGTH", "TBDPEN_T5_LABEL_SMOOTHING"},
        )
        self.assertEqual(changed(no_rarity), {"TBDPEN_T5_RARITY_GAMMA"})
        self.assertEqual(
            changed(no_boundary),
            {"TBDPEN_T5_BOUNDARY_LAMBDA", "TBDPEN_T5_LABEL_SMOOTHING"},
        )
        for resolved in (full, ce, no_rarity, no_boundary):
            self.assertEqual(resolved["TBDPEN_T5_DIRECTED_RECLAIM"], "0")
            self.assertEqual(resolved["TBDPEN_T5_DETERMINISTIC_ROUTE"], "1")
            self.assertEqual(resolved["TBDPEN_T5_ROUTER_SEED"], "42")

    def test_crossed_rows_and_aliases(self):
        self.assertEqual((ABLATION_ROWS["no_c1"].expert_variant, ABLATION_ROWS["no_c1"].router_variant),
                         ("full", "simple"))
        self.assertEqual((ABLATION_ROWS["no_c2"].expert_variant, ABLATION_ROWS["no_c2"].router_variant),
                         ("ce_only", "full"))
        self.assertEqual((ABLATION_ROWS["no_c1_no_c2"].expert_variant,
                          ABLATION_ROWS["no_c1_no_c2"].router_variant),
                         ("ce_only", "simple"))
        self.assertEqual(normalize_ablation("-c1"), "no_c1")
        self.assertEqual(normalize_ablation("-c1-c2"), "no_c1_no_c2")

        full_router = ROUTER_PRESETS["full"]
        gaussian = ROUTER_PRESETS["gaussian_score"]
        no_topology = ROUTER_PRESETS["no_topology_witness"]
        self.assertEqual(gaussian.K, full_router.K)
        self.assertEqual(gaussian.shrinkage, full_router.shrinkage)
        self.assertEqual(gaussian.router_mode, full_router.router_mode)
        self.assertEqual(gaussian.score_dist, "gaussian")
        self.assertEqual(no_topology.K, full_router.K)
        self.assertEqual(no_topology.score_dist, full_router.score_dist)
        self.assertEqual(no_topology.router_mode, "residual")
        self.assertEqual(no_topology.n_boundary, 0)

        statistical_k5 = ROUTER_PRESETS["statistical_k5"]
        self.assertEqual(list(ROUTER_CONTROL_ROWS), [
            "statistical_k5", "gaussian_k5", "student_k5_no_shrinkage",
            "proper_logistic", "ocrg_observed_only", "ocrg_stability_only",
            "ocrg_no_trust_region", "ocrg_full",
        ])
        for preset in [ROUTER_PRESETS[name] for name in ROUTER_CONTROL_ROWS]:
            self.assertEqual(preset.K, 5)
        self.assertEqual(statistical_k5.router_mode, "score")
        gaussian_k5 = ROUTER_PRESETS["gaussian_k5"]
        self.assertEqual(gaussian_k5.router_mode, "score")
        self.assertEqual(gaussian_k5.shrinkage, "ss_diag")
        self.assertEqual(gaussian_k5.score_dist, "gaussian")
        no_shrinkage = ROUTER_PRESETS["student_k5_no_shrinkage"]
        self.assertEqual(no_shrinkage.router_mode, "score")
        self.assertEqual(no_shrinkage.shrinkage, "none")
        self.assertEqual(no_shrinkage.score_dist, "student_t")
        for name in [
            "proper_logistic", "ocrg_observed_only", "ocrg_stability_only",
            "ocrg_no_trust_region", "ocrg_full",
        ]:
            preset = ROUTER_PRESETS[name]
            self.assertEqual(preset.router_mode, "tilt")
            self.assertEqual(preset.shrinkage, full_router.shrinkage)
            self.assertEqual(preset.score_dist, "student_t")
            self.assertEqual(preset.n_confident, 0)
            self.assertEqual(preset.n_boundary, 0)
            self.assertNotEqual(preset.tilt_objective, "none")
            self.assertEqual(ablation_row(name).expert_variant, "full")

    def test_run_names_are_superni_metric_safe(self):
        names = planned_run_names("sigroute", "superni_order1", 42)
        self.assertTrue(all("superni" in value for value in names.values()))
        self.assertEqual(names["full"], "sigroute_t5l_superni_order1_s42")
        self.assertEqual(
            names["router_full_offline"],
            "sigroute_router_full_offline_t5l_superni_order1_s42",
        )

    def test_official_training_protocol_is_machine_independent(self):
        args = suite_parser().parse_args([])
        env = _protocol_environment(args, "full", "superni_order1")
        self.assertEqual(
            (env["BSZ"], env["GA"], env["EVAL_BSZ"], env["EVAL_EVERY"]),
            ("8", "2", "64", "5"),
        )
        self.assertEqual(env["SUPERNI_EPOCHS"], "30")
        self.assertEqual(env["LORA_R"], "4")
        self.assertEqual(env["TBDPEN_T5_DIRECTED_RECLAIM"], "0")

    def test_full_run_override_does_not_alias_long_to_superni_order2(self):
        args = suite_parser().parse_args(["--full-run-o2", "superni-o2-full"])
        self.assertEqual(
            _full_run_override(args, "superni_order2"),
            "superni-o2-full",
        )
        self.assertIsNone(_full_run_override(args, "long_order3"))
        args.full_run = "long-o3-full"
        self.assertEqual(_full_run_override(args, "long_order3"), "long-o3-full")

    def test_independent_expert_prepare_never_launches_full_training_or_eval(self):
        args = suite_parser().parse_args(["--dry-run", "--stage", "prepare"])
        with patch("run_t5_ablation_study._run") as mocked:
            run_order_prepare(args, "superni_order1", "no_rarity")
        commands = [call.args[0] for call in mocked.call_args_list]
        flattened = [" ".join(map(str, command)) for command in commands]
        self.assertEqual(len(commands), 3)
        self.assertIn("--phase extract", flattened[0])
        self.assertIn("--variant full", flattened[1])
        self.assertIn("--phase train", flattened[2])
        self.assertIn("expert_no_rarity", flattened[2])
        self.assertTrue(all("--phase eval" not in command for command in flattened))
        self.assertTrue(all("--ablation_name expert_full" not in command for command in flattened))

    def test_router_prepare_and_evaluate_are_separate(self):
        args = suite_parser().parse_args(["--dry-run", "--stage", "prepare"])
        with patch("run_t5_ablation_study._run") as mocked:
            run_order_prepare(args, "superni_order1", "gaussian")
        prepared = [" ".join(map(str, call.args[0])) for call in mocked.call_args_list]
        self.assertEqual(len(prepared), 3)
        self.assertIn("--variant full", prepared[1])
        self.assertIn("--variant gaussian_score", prepared[2])
        self.assertTrue(all("--phase train" not in command for command in prepared))
        self.assertTrue(all("--phase eval" not in command for command in prepared))

        args.stage = "evaluate"
        with patch("run_t5_ablation_study._run") as mocked:
            run_order_evaluate(args, "superni_order1", "no_c1")
        evaluated = [" ".join(map(str, call.args[0])) for call in mocked.call_args_list]
        self.assertEqual(len(evaluated), 1)
        self.assertIn("--phase eval", evaluated[0])
        self.assertIn("--expert_run sigroute_t5l_superni_order1_s42", evaluated[0])
        self.assertIn("--router_run sigroute_router_simple_t5l_superni_order1_s42", evaluated[0])

    def test_clean_router_control_prepare_is_independent(self):
        args = suite_parser().parse_args([
            "--dry-run", "--stage", "prepare", "--regret-cache-dir", "regret"
        ])
        with patch("run_t5_ablation_study._run") as mocked:
            run_order_prepare(args, "superni_order1", "ocrg_full")
        prepared = [" ".join(map(str, call.args[0])) for call in mocked.call_args_list]
        self.assertEqual(len(prepared), 2)
        self.assertIn("--phase extract", prepared[0])
        self.assertIn("--variant ocrg_full", prepared[1])
        self.assertIn("--regret-cache-dir", prepared[1])
        self.assertNotIn("--bootstrap-run-dir", prepared[1])
        self.assertTrue(all("--phase train" not in command for command in prepared))

    def test_ready_metrics_print_record_supports_long_exact_match(self):
        order = "long_order3"
        tasks = list(ORDERS[order])
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            for round_idx, current_task in enumerate(tasks, 1):
                out = base / "run" / "outputs" / f"{round_idx}-{current_task}"
                out.mkdir(parents=True)
                payload = {
                    f"predict_exact_match_for_{task}": 80.0
                    for task in tasks[:round_idx]
                }
                (out / "all_results.json").write_text(json.dumps(payload))
            record = _load_ready_metrics(base, "run", order)
        self.assertEqual(record["metric"], "exact_match")
        self.assertAlmostEqual(record["AP"], 80.0)
        self.assertAlmostEqual(record["FT"], 0.0)


class RouterBuilderSmokeTest(unittest.TestCase):
    @staticmethod
    def _regret_manifest(
        *, order: str, round_number: int, task: str, prefix: list[str], n: int
    ) -> dict:
        checkpoint = {
            "files": {
                "lora_weights_A.pt": {"bytes": 300, "sha256": "a" * 64},
                "lora_weights_B.pt": {"bytes": 300, "sha256": "b" * 64},
            }
        }
        payload = {
            "protocol": REGRET_CACHE_PROTOCOL,
            "order": order,
            "task": task,
            "round": round_number,
            "task_prefix": prefix,
            "split": "dev",
            "max_examples": n,
            "n_examples": n,
            "examples": {"count": n, "sha256": "e" * 64},
            "expert_checkpoints": [checkpoint for _ in prefix],
            "expert_bank_fingerprint": "f" * 64,
            "model": {},
            "generation": {},
            "decoded_metric": "rougeL",
            "include_nll": False,
        }
        encoded = json.dumps(
            payload, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return {**payload, "fingerprint": hashlib.sha256(encoded).hexdigest()}

    @staticmethod
    def _builder_command(
        emb: Path,
        run_dir: Path,
        tasks: list[str],
        variant: str,
        regret: Path | None = None,
    ) -> list[str]:
        command = [
            sys.executable,
            str(ROOT / "src/sigroute/ablation/router_build.py"),
            "--order",
            "superni_order1",
            "--task-order",
            ",".join(tasks),
            "--variant",
            variant,
            "--embedding-dir",
            str(emb),
            "--run-dir",
            str(run_dir),
            "--residual-max-samples",
            "5",
            "--residual-epochs",
            "1",
            "--n-confident",
            "1",
            "--n-boundary",
            "0",
        ]
        if ROUTER_PRESETS[variant].router_mode == "tilt":
            command += [
                "--regret-cache-dir", str(regret),
                "--tilt-epochs", "2",
                "--stability-samples-per-task", "2",
            ]
        return command

    def test_autogenerated_regret_cache_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            cache = cache_dir / "01-alpha.npz"
            np.savez_compressed(
                cache,
                decoded_losses=np.zeros((3, 1), dtype=np.float32),
                expert_task_ids=np.asarray(["alpha"]),
                example_indices=np.arange(3, dtype=np.int64),
                source_task=np.asarray("alpha"),
                split=np.asarray("dev"),
            )
            cache.with_suffix(".manifest.json").write_text(json.dumps({
                "split": "dev",
                "task_prefix": ["alpha"],
                "fingerprint": "autogen_01_alpha",
            }))
            with self.assertRaisesRegex(ValueError, "Synthetic/unverifiable"):
                _load_regret_cache(
                    cache_dir,
                    "superni_order1",
                    1,
                    "alpha",
                    ["alpha"],
                    "decoded_losses",
                )

    def test_all_router_variants_build_causal_prefixes(self):
        rng = np.random.default_rng(7)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            emb = root / "emb"
            regret = root / "regret"
            regret.mkdir()
            tasks = ["alpha", "beta"]
            for idx, task in enumerate(tasks):
                task_dir = emb / task
                task_dir.mkdir(parents=True)
                values = rng.normal(loc=idx * 2.0, scale=0.7, size=(12, 6)).astype(np.float32)
                np.savez_compressed(task_dir / "train.npz", embeddings=values)
                np.savez_compressed(task_dir / "dev.npz", embeddings=values[:5])
                prefix = tasks[: idx + 1]
                losses = np.ones((5, idx + 1), dtype=np.float32)
                losses[:, idx] = 0.0
                cache = regret / f"{idx + 1:02d}-{task}.npz"
                np.savez_compressed(
                    cache,
                    decoded_losses=losses,
                    expert_task_ids=np.asarray(prefix),
                    example_indices=np.arange(5, dtype=np.int64),
                    source_task=np.asarray(task),
                    split=np.asarray("dev"),
                )
                cache.with_suffix(".manifest.json").write_text(json.dumps(
                    self._regret_manifest(
                        order="superni_order1",
                        round_number=idx + 1,
                        task=task,
                        prefix=prefix,
                        n=5,
                    )
                ))

            for variant in ROUTER_CONTROL_ROWS:
                run_dir = root / variant
                command = self._builder_command(emb, run_dir, tasks, variant, regret)
                result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
                self.assertEqual(result.returncode, 0, msg=result.stdout + result.stderr)

                final_dir = run_dir / "outputs" / "2-beta" / "saved_weights"
                self.assertTrue((final_dir / "tbdpen_stats.npz").is_file())
                self.assertTrue((final_dir / "tbdpen_energy.pt").is_file())
                manifest = json.loads((final_dir / "ablation_router_manifest.json").read_text())
                self.assertEqual(manifest["task_prefix"], tasks)
                self.assertEqual(manifest["signature_samples"], 12)
                self.assertEqual(manifest["residual_samples"], 5)
                self.assertFalse(manifest["dr_enabled"])
                self.assertIsNone(manifest["bootstrap_identity"])
                self.assertEqual(
                    manifest["router"]["partition_mode"],
                    ROUTER_PRESETS[variant].partition_mode,
                )

                router = TBDPENRouter(d=6)
                router.load(str(final_dir))
                self.assertEqual(list(router.signatures), tasks)
                self.assertEqual(router.router_mode, ROUTER_PRESETS[variant].router_mode)
                self.assertEqual(router.score_dist, ROUTER_PRESETS[variant].score_dist)
                self.assertEqual(router.partition_mode, ROUTER_PRESETS[variant].partition_mode)
                self.assertEqual(router.tilt_objective, ROUTER_PRESETS[variant].tilt_objective)
                if ROUTER_PRESETS[variant].router_mode == "tilt":
                    self.assertEqual(len(router.tilt_heads), len(tasks))
                    self.assertTrue((final_dir / "ocrg_diagnostics.json").is_file())
                preds, post = router.route(np.zeros((3, 6), dtype=np.float32))
                self.assertEqual(preds.shape, (3,))
                self.assertEqual(post.shape, (3, 2))
                self.assertTrue(np.isfinite(post).all())

    def test_router_branch_bootstraps_full_round_one(self):
        rng = np.random.default_rng(9)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            emb = root / "emb"
            tasks = ["alpha", "beta"]
            for idx, task in enumerate(tasks):
                task_dir = emb / task
                task_dir.mkdir(parents=True)
                values = rng.normal(idx * 2.0, 0.5, size=(12, 6)).astype(np.float32)
                np.savez_compressed(task_dir / "train.npz", embeddings=values)

            full_dir = root / "full"
            full = subprocess.run(
                self._builder_command(emb, full_dir, tasks, "full"),
                cwd=ROOT,
                text=True,
                capture_output=True,
            )
            self.assertEqual(full.returncode, 0, msg=full.stdout + full.stderr)

            branch_dir = root / "gaussian"
            command = self._builder_command(emb, branch_dir, tasks, "gaussian_score")
            command += ["--bootstrap-run-dir", str(full_dir)]
            branch = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
            self.assertEqual(branch.returncode, 0, msg=branch.stdout + branch.stderr)

            first = branch_dir / "outputs/1-alpha/saved_weights"
            manifest = json.loads((first / "ablation_router_manifest.json").read_text())
            self.assertIsNotNone(manifest["bootstrap_identity"])
            self.assertEqual(manifest["residual_metrics"]["bootstrapped_from_full_round1"], 1.0)
            router = TBDPENRouter(d=6)
            router.load(str(first))
            self.assertEqual(router.score_dist, "gaussian")
            self.assertEqual(list(router.signatures), ["alpha"])

            clean_command = self._builder_command(
                emb,
                root / "invalid_statistical_bootstrap",
                tasks,
                "statistical_k5",
            )
            clean_command += ["--bootstrap-run-dir", str(full_dir)]
            rejected = subprocess.run(
                clean_command,
                cwd=ROOT,
                text=True,
                capture_output=True,
            )
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("must be built independently", rejected.stderr)


class QuickRouterControlSmokeTest(unittest.TestCase):
    def test_prepared_router_print_metric_needs_no_expert_bank(self):
        rng = np.random.default_rng(37)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            emb = root / "emb"
            tasks = ["alpha", "beta"]
            router = TBDPENRouter(
                d=4,
                K=1,
                til_degradation=False,
                router_mode="score",
                deterministic_inference=True,
                device="cpu",
            )
            for idx, task in enumerate(tasks):
                task_dir = emb / task
                task_dir.mkdir(parents=True)
                train = rng.normal(idx * 5.0, 0.2, size=(10, 4)).astype(np.float32)
                test = rng.normal(idx * 5.0, 0.2, size=(4, 4)).astype(np.float32)
                np.savez_compressed(task_dir / "test.npz", embeddings=test)
                router.add_task(task, train)
            saved = root / "outputs/logs_and_outputs/run/outputs/2-beta/saved_weights"
            router.save(str(saved))
            args = SimpleNamespace(model="t5-large", data_dir=root, gpu_ids="0")
            with (
                patch("run_t5_ablation_study.ROOT", root),
                patch.dict("run_t5_ablation_study.ORDERS", {"superni_order1": tasks}),
                patch(
                    "run_t5_ablation_study._ensure_router_test_embeddings",
                    return_value=emb,
                ),
            ):
                record = _router_ready_record(
                    args, "superni_order1", "statistical_k1", "run"
                )
            self.assertEqual(record["metric"], "routing_micro_accuracy")
            self.assertEqual(record["total"], 8)
            self.assertEqual(record["errors"], 8 - record["correct"])
            self.assertEqual(record["K_t_by_task"], {"alpha": 1, "beta": 1})

    def test_quick_ladder_honors_deterministic_route_and_residual_cap(self):
        rng = np.random.default_rng(31)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task_dir = root / "emb" / "alpha"
            task_dir.mkdir(parents=True)
            train = rng.normal(size=(12, 6)).astype(np.float32)
            test = rng.normal(size=(4, 6)).astype(np.float32)
            np.savez_compressed(task_dir / "train.npz", embeddings=train)
            np.savez_compressed(
                task_dir / "test.npz",
                embeddings=test,
                task_names=np.array(["alpha"] * len(test)),
            )
            output = root / "out"
            command = [
                sys.executable,
                str(ROOT / "entrypoints" / "run_continual_routing.py"),
                "--embedding_dir", str(root / "emb"),
                "--output_dir", str(output),
                "--task_order", "alpha",
                "--eval_split", "test",
                "--device", "cpu",
                "--router_type", "tbdpen",
                "--no_til_degradation",
                "--srt_K_components", "1",
                "--srt_shrinkage", "ss_diag",
                "--router_mode", "residual",
                "--n_confident", "0",
                "--n_boundary", "0",
                "--residual_epochs", "1",
                "--srt_max_emb_samples", "0",
                "--strict_sample_cap",
                "--residual_max_samples", "5",
                "--deterministic_inference",
            ]
            result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, msg=result.stdout + result.stderr)
            self.assertIn("[routing-ready] ===== READY-TO-COPY =====", result.stdout)
            ready = json.loads(result.stdout.strip().splitlines()[-1])
            self.assertEqual(ready["K_cap"], 1)
            self.assertEqual(ready["K_t_by_task"], {"alpha": 1})
            self.assertEqual(ready["total"], 4)
            payload = json.loads((output / "routing_results.json").read_text())
            self.assertTrue(payload["config"]["deterministic_inference"])
            self.assertEqual(payload["config"]["residual_max_samples"], 5)
            self.assertEqual(payload["rounds"][0]["signature_samples"], 12)
            self.assertEqual(payload["rounds"][0]["residual_samples"], 5)


class SummarySmokeTest(unittest.TestCase):
    def test_summary_uses_complete_continual_matrix(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "logs"
            names = planned_run_names("probe", "superni_order1", 42)
            run_names = {
                "full": names["full"],
                **{row: names[f"eval_{row}"] for row in ABLATION_ROWS},
            }
            tasks = list(SUPERNI_ORDERS["superni_order1"])
            for row_idx, run_name in enumerate(run_names.values()):
                for round_idx, current_task in enumerate(tasks, 1):
                    out = base / run_name / "outputs" / f"{round_idx}-{current_task}"
                    out.mkdir(parents=True)
                    metrics = {
                        f"predict_eval_rougeL_for_{task}": float(60 - row_idx - (round_idx - task_idx - 1))
                        for task_idx, task in enumerate(tasks[:round_idx])
                    }
                    (out / "all_results.json").write_text(json.dumps(metrics), encoding="utf-8")

            out_prefix = root / "summary"
            command = [
                sys.executable,
                str(ROOT / "src/sigroute/evaluation/summarize_ablations.py"),
                "--orders",
                "superni_order1",
                "--prefix",
                "probe",
                "--base-dir",
                str(base),
                "--out-prefix",
                str(out_prefix),
            ]
            result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, msg=result.stdout + result.stderr)
            records = json.loads(out_prefix.with_suffix(".json").read_text())
            self.assertEqual(len(records), 8)
            self.assertIn("O1_AP", records[0])
            self.assertIn("O1_FT", records[0])
            self.assertNotIn("O2_AP", records[0])
            self.assertTrue(out_prefix.with_suffix(".csv").is_file())
            self.assertTrue(out_prefix.with_suffix(".md").is_file())


if __name__ == "__main__":
    unittest.main()
