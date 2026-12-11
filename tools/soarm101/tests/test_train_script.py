# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Launcher review tests: no Pod connection, model loading, or GPU work."""
import importlib.util
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest

TOOLS = Path(__file__).resolve().parents[1]
SCRIPT = TOOLS.parent.parent / "outputs/soarm101/configs/train_pi05_pick30.sh"
OVERRIDES = (
    "TRAIN_ITERS", "GLOBAL_BATCH_SIZE", "PER_DEVICE_BATCH_SIZE", "LR_BASE",
    "LR_WARMUP_ITERS", "MIN_LR", "SAVE_INTERVAL", "NUM_WORKERS", "SEED",
    "RUN_NAME", "POLICY_PYTHON", "BASH_ENV",
)


@unittest.skipUnless(SCRIPT.is_file(), "requires local Pick30 training launcher")
class LauncherReviewTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="launcher_review_")
        self.addCleanup(self.temp.cleanup)
        self.marker = Path(self.temp.name) / "python_was_called"
        self.fake_python = Path(self.temp.name) / "python_stub"
        self.fake_python.write_text(
            "#!/usr/bin/env bash\nprintf called > " + shlex.quote(str(self.marker)) + "\nexit 77\n"
        )
        self.fake_python.chmod(0o700)
        self.env = dict(os.environ)
        for key in OVERRIDES:
            self.env.pop(key, None)
        self.env.update(POLICY_PYTHON=str(self.fake_python), RUN_NAME="review_no_launch")

    def run_script(self, *args, **overrides):
        result = subprocess.run(
            ["bash", str(SCRIPT), *args], env={**self.env, **overrides},
            text=True, capture_output=True, timeout=10,
        )
        self.assertFalse(self.marker.exists(), "Review/guard path executed Python")
        return result

    def tokens(self, result):
        self.assertEqual(result.returncode, 0, result.stderr)
        return shlex.split(result.stdout.splitlines()[-1])

    def test_bash_syntax(self):
        result = subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_help_never_launches(self):
        result = self.run_script("--help")
        self.assertEqual(result.returncode, 0)
        self.assertIn("6000 updates", result.stdout)

    def test_default_review_has_formal_budget_and_explicit_paths(self):
        result = self.run_script("--print-command")
        tokens = self.tokens(result)
        self.assertIn("GPU_ID", result.stdout)
        self.assertEqual(tokens[tokens.index("--train-iters") + 1], "6000")
        self.assertEqual(tokens[tokens.index("--save-interval") + 1], "1000")
        self.assertEqual(tokens[tokens.index("--per-device-batch-size") + 1], "16")
        self.assertEqual(tokens[tokens.index("--lr-base") + 1], "2.5e-5")
        self.assertEqual(tokens[tokens.index("--lr-warmup-iters") + 1], "1000")
        self.assertEqual(tokens[tokens.index("--min-lr") + 1], "5e-6")
        self.assertEqual(tokens[tokens.index("--gradient-accumulation-steps") + 1], "16")
        self.assertIn("global_batch=256", result.stdout)
        self.assertIn("--save-training-state", tokens)
        self.assertIn("--save-processor-config", tokens)
        self.assertIn("--no-resume", tokens)

    def test_gpu_environment_is_not_an_allocation(self):
        result = self.run_script("--print-command", CUDA_VISIBLE_DEVICES="0,1,2,3")
        self.tokens(result)
        self.assertIn("GPU_ID", result.stdout)

    def test_start_without_gpu_is_rejected_before_python(self):
        result = self.run_script()
        self.assertEqual(result.returncode, 2)
        self.assertIn("GPU allocation is required", result.stderr)

    def test_gpu_review_keeps_global_batch_256(self):
        # Command-display checks only: these IDs do not allocate GPUs.
        for ids, count, accumulation in (
            ("1", "1", "16"), ("1,2", "2", "8"),
            ("1,2,3,4", "4", "4"), ("0,1,2,3,4,5,6,7", "8", "2"),
        ):
            with self.subTest(gpu_count=count):
                result = self.run_script("--gpus", ids, "--print-command")
                tokens = self.tokens(result)
                self.assertEqual(tokens[tokens.index("--nproc_per_node") + 1], count)
                self.assertEqual(tokens[tokens.index("--gradient-accumulation-steps") + 1], accumulation)
                self.assertIn("global_batch=256", result.stdout)

    def test_invalid_gpu_lists_are_rejected(self):
        for value in ("1,1", "8", "-1", "0,,1", "1, 2"):
            with self.subTest(value=value):
                self.assertEqual(self.run_script("--gpus", value, "--print-command").returncode, 2)

    def test_incompatible_global_batch_is_rejected(self):
        result = self.run_script("--gpus", "1,2", "--print-command", GLOBAL_BATCH_SIZE="7")
        self.assertEqual(result.returncode, 2)
        self.assertIn("divisible", result.stderr)

    def test_bad_budget_or_run_names_are_rejected(self):
        for overrides in (
            {"TRAIN_ITERS": "0"}, {"TRAIN_ITERS": "10001"},
            {"LR_WARMUP_ITERS": "10000"}, {"NUM_WORKERS": "-1"},
            {"RUN_NAME": "../outside"}, {"RUN_NAME": "/outside"},
        ):
            with self.subTest(overrides=overrides):
                self.assertEqual(self.run_script("--print-command", **overrides).returncode, 2)

    def test_zero_workers_omits_multiprocessing_context(self):
        tokens = self.tokens(self.run_script("--print-command", NUM_WORKERS="0"))
        self.assertNotIn("--dataloader-multiprocessing-context", tokens)
        self.assertNotIn("--dataloader-prefetch-factor", tokens)

    def test_formal_environment_overrides_are_applied(self):
        tokens = self.tokens(self.run_script(
            "--print-command", TRAIN_ITERS="12000", SAVE_INTERVAL="3000", LR_WARMUP_ITERS="600"
        ))
        self.assertEqual(tokens[tokens.index("--train-iters") + 1], "12000")
        self.assertEqual(tokens[tokens.index("--save-interval") + 1], "3000")
        self.assertEqual(tokens[tokens.index("--lr-warmup-iters") + 1], "600")

    def test_source_is_rejected(self):
        result = subprocess.run(
            ["bash", "-c", 'source "$1"', "_", str(SCRIPT)], env=self.env,
            text=True, capture_output=True, timeout=10,
        )
        self.assertEqual(result.returncode, 2)
        self.assertFalse(self.marker.exists())

    def test_inline_preflight_python_compiles_without_execution(self):
        code = SCRIPT.read_text().split("<<'PY'\n", 1)[1].split("\nPY\n", 1)[0]
        compile(code, "launcher_preflight", "exec")

    def test_formal_arguments_parse_with_native_training_args(self):
        # CPU-only import of the native dataclass/CLI generator, not the trainer.
        path = TOOLS.parent.parent / "loongforge/embodied/train/training_args.py"
        if not path.is_file():
            self.skipTest("legacy launcher requires the legacy training CLI")
        spec = importlib.util.spec_from_file_location("so101_formal_cli_review", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        self.addCleanup(sys.modules.pop, spec.name, None)
        spec.loader.exec_module(module)
        tokens = self.tokens(self.run_script("--print-command"))
        namespace = module.build_arg_parser().parse_args(tokens[tokens.index("--model-name"):])
        self.assertEqual(namespace.overrides, [])
        args = module.TrainingArgs(**{k: v for k, v in vars(namespace).items() if k != "overrides"})
        self.assertEqual(args.train_iters, 6000)
        self.assertEqual(args.per_device_batch_size, 16)
        self.assertEqual(args.gradient_accumulation_steps, 16)
        self.assertEqual(args.lr_base, 2.5e-5)
        self.assertEqual(args.lr_warmup_iters, 1000)
        self.assertEqual(args.min_lr, 5e-6)
        self.assertEqual(args.save_interval, 1000)
        self.assertEqual(args.optimizer, "AdamW")
        self.assertEqual(args.dtype, "bfloat16")
        self.assertEqual(args.dataloader_multiprocessing_context, "spawn")
        self.assertTrue(args.save_training_state and args.save_processor_config)
        self.assertFalse(args.resume or args.async_save)


if __name__ == "__main__":
    unittest.main()
