from __future__ import annotations

import json
import os
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

from src.sigroute.evaluation.prediction_cache import (
    checkpoint_identity,
    router_checkpoint_identity,
)
from src.sigroute.ablation.provenance import (
    validate_eval,
    validate_train,
)
from src.sigroute.ablation.expert_bank_check import validate_expert_bank


def _checkpoint(path: Path) -> Path:
    path.mkdir(parents=True)
    (path / "lora_weights_A.pt").write_bytes(b"A" * 300)
    (path / "lora_weights_B.pt").write_bytes(b"B" * 300)
    (path / "tbdpen_stats.npz").write_bytes(b"S" * 300)
    (path / "tbdpen_energy.pt").write_bytes(b"E" * 300)
    return path


class AblationProvenanceTest(unittest.TestCase):
    def test_expert_bank_preflight_fails_closed_and_hashes_complete_bank(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run"
            tasks = ["alpha", "beta"]
            for round_number, task in enumerate(tasks, 1):
                saved = run / "outputs" / f"{round_number}-{task}" / "saved_weights"
                saved.mkdir(parents=True)
                (saved / "lora_weights_A.pt").write_bytes(b"A" * 300)
                (saved / "lora_weights_B.pt").write_bytes(b"B" * 300)
            bank = validate_expert_bank(run, tasks, order="test_order")
            self.assertEqual(bank["tasks"], tasks)
            self.assertEqual(len(bank["expert_checkpoints"]), 2)
            self.assertEqual(len(bank["fingerprint"]), 64)

            (run / "outputs/2-beta/saved_weights/lora_weights_B.pt").unlink()
            with self.assertRaisesRegex(FileNotFoundError, "synthetic fallback is forbidden"):
                validate_expert_bank(run, tasks, order="test_order")

    def test_train_manifest_detects_artifact_mutation(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            os.environ,
            {"TBDPEN_T5_K": "5", "TBDPEN_T5_DIRECTED_RECLAIM": "0"},
            clear=True,
        ):
            saved = _checkpoint(Path(tmp) / "saved_weights")
            protocol = {
                "per_device_train_batch_size": 8,
                "per_device_eval_batch_size": 64,
                "gradient_accumulation_steps": 2,
                "learning_rate": 3e-4,
                "num_train_epochs": 30.0,
                "lr_scheduler_type": "constant",
                "warmup_steps": 0,
                "max_source_length": 512,
                "max_target_length": 50,
                "generation_max_length": 50,
                "bf16": False,
                "fp16": False,
                "gradient_checkpointing": False,
            }
            manifest = {
                "ablation": "expert_full",
                "mode": "train",
                "model": "google-t5/t5-large",
                "lora_r": 4,
                "lora_alpha": 32.0,
                "lora_dropout": 0.0,
                "seed": 42,
                "task": "alpha",
                "task_prefix": ["alpha"],
                "srt_max_emb_samples": 500,
                "router_source_path": None,
                "router_source_identity": None,
                "artifact_identity": {
                    "expert": checkpoint_identity(saved),
                    "router": router_checkpoint_identity(saved),
                },
                "training_protocol": protocol,
                "tbdpen_t5_env": dict(os.environ),
            }
            manifest_path = saved / "ablation_manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            args = Namespace(
                manifest=manifest_path,
                ablation="expert_full",
                model="google-t5/t5-large",
                lora_r=4,
                lora_alpha=32.0,
                lora_dropout=0.0,
                seed=42,
                task="alpha",
                task_prefix="alpha",
                srt_max_emb_samples=500,
                router_source=None,
                train_bsz=8,
                eval_bsz=64,
                grad_accum=2,
                learning_rate=3e-4,
                epochs=30.0,
                lr_scheduler="constant",
                warmup_steps=0,
                max_source_length=512,
                max_target_length=50,
                generation_max_length=50,
                bf16=0,
                gradient_checkpointing=0,
            )
            self.assertEqual(validate_train(args), [])
            (saved / "lora_weights_B.pt").write_bytes(b"changed" * 50)
            self.assertTrue(any("artifact content" in error for error in validate_train(args)))

    def test_eval_manifest_binds_all_sources(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            os.environ,
            {"TBDPEN_T5_GEO_LOSS": "0", "TBDPEN_T5_DIRECTED_RECLAIM": "0"},
            clear=True,
        ):
            root = Path(tmp)
            previous = _checkpoint(root / "expert_0")
            current = _checkpoint(root / "expert_1")
            router = _checkpoint(root / "router")
            out = root / "eval"
            out.mkdir()
            cache = root / "cache"
            manifest = {
                "ablation": "no_c1",
                "mode": "cross_eval",
                "model": "google-t5/t5-large",
                "lora_r": 4,
                "lora_alpha": 32.0,
                "lora_dropout": 0.0,
                "seed": 42,
                "task": "beta",
                "task_prefix": ["alpha", "beta"],
                "previous_lora_paths": [str(previous)],
                "current_lora_path": str(current),
                "router_path": str(router),
                "prediction_cache_dir": str(cache),
                "expert_checkpoint_ids": [
                    checkpoint_identity(previous),
                    checkpoint_identity(current),
                ],
                "router_checkpoint_id": router_checkpoint_identity(router),
                "evaluation_protocol": {
                    "per_device_eval_batch_size": 64,
                    "max_source_length": 512,
                    "max_target_length": 50,
                    "generation_max_length": 50,
                },
                "tbdpen_t5_env": dict(os.environ),
            }
            manifest_path = out / "evaluation_sources.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            args = Namespace(
                manifest=manifest_path,
                ablation="no_c1",
                model="google-t5/t5-large",
                lora_r=4,
                lora_alpha=32.0,
                lora_dropout=0.0,
                seed=42,
                task="beta",
                task_prefix="alpha,beta",
                previous_experts=str(previous),
                current_expert=str(current),
                router=str(router),
                prediction_cache=str(cache),
                eval_bsz=64,
                max_source_length=512,
                max_target_length=50,
                generation_max_length=50,
            )
            self.assertEqual(validate_eval(args), [])
            args.router = str(current)
            self.assertTrue(validate_eval(args))


if __name__ == "__main__":
    unittest.main()
