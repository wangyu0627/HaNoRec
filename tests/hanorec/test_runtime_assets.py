"""Exercise the public launchers, config propagation and checkpoint pairing."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from hanorec.cli.run import parse, stages, hardness_command
from hanorec.engine import checkpoint_signature, verify_checkpoint

ROOT = Path(__file__).resolve().parents[2]


class RuntimeAssetsTest(unittest.TestCase):
    def test_model_identity_does_not_depend_on_relative_path(self):
        relative = parse(["--model", "tests/../hanorec", "--repo-root", "tests/.."])
        absolute = parse(["--model", str(Path.cwd() / "hanorec"), "--repo-root", str(Path.cwd())])
        self.assertEqual(relative.model, absolute.model)
        self.assertEqual(relative.repo_root, absolute.repo_root)

    def test_all_recipes(self):
        for dataset in ("microlens", "netflix", "movielens"):
            for hit in (1, 3):
                for text in (True, False):
                    with self.subTest(dataset=dataset, hit=hit, text=text):
                        cfg = parse(["--dataset", dataset, "--hit", str(hit)], text_only=text)
                        self.assertEqual(stages(cfg), ("sft", "dpo"))
                        self.assertEqual(cfg.epochs, 10 if text else 5)
                        self.assertEqual(cfg.top_k, 10)
                        self.assertEqual(cfg.hanorec_noise_sigma, .05 if dataset == "microlens" else .1)
                        self.assertEqual((cfg.learning_rate, cfg.lora_rank, cfg.gradient_accumulation_steps),
                                         (1e-4, 8, 8))
                        self.assertEqual(cfg.pref_beta, .1)
                        self.assertIn(f"{cfg.mode}_hit{hit}", str(cfg.run_dir))

    def test_aliases_and_propagation(self):
        cfg = parse(["--training_mode", "dpo", "--do_train", "--dataset", "movielens",
                     "--top-k", "17", "--seed", "123", "--epochs", "2", "--text-only",
                     "--model_name", "local", "--skip-prepare", "--train_sample_size", "32"])
        self.assertEqual(stages(cfg), ("dpo",))
        cmd = hardness_command(cfg)
        for key, val in [("--top-k", "17"), ("--seed", "123"), ("--model", cfg.model)]:
            self.assertEqual(cmd[cmd.index(key)+1], val)
        for flag in ("--validate-only", "--text-only"):
            self.assertIn(flag, cmd)
        self.assertEqual((cfg.epochs, cfg.train_sample_size), (2, 32))

    def test_cli_dry_run(self):
        with TemporaryDirectory() as temp:
            for script, mode in (("main_mllm.py", "mllm"), ("main_llm.py", "llm"),
                                 ("scripts/train_hanorec.py", "mllm")):
                result = subprocess.run([sys.executable, str(ROOT / script), "--do_predict",
                    "--training_mode", "dpo", "--hit", "3", "--dataset", "netflix",
                    "--repo-root", temp, "--dry-run"], cwd=temp, text=True,
                    encoding="utf-8", capture_output=True, check=True)
                plan = json.loads(result.stdout)
                self.assertEqual(plan["config"]["mode"], mode)
                self.assertEqual(plan["config"]["dataset"], "netflix")
                self.assertEqual(plan["prediction_stage"], "dpo")
            self.assertEqual(list(Path(temp).iterdir()), [])

    def test_incorrect_adapter_rejected(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "epoch-1"
            path.mkdir()
            for name in ("adapter_config.json", "adapter_model.safetensors"):
                (path / name).write_bytes(b"fixture")
            meta = dict(stage="dpo", epoch=1, identity={"hit": 1}, sft_parent="sft-A",
                        weights=checkpoint_signature(path))
            (root / "best.json").write_text(json.dumps(meta), encoding="utf-8")
            self.assertEqual(verify_checkpoint(root, "dpo", {"hit": 1}, "sft-A")[0], path)
            for stage, hit, adapter in [("sft", 1, "sft-A"), ("dpo", 3, "sft-A"), ("dpo", 1, "sft-B")]:
                with self.assertRaises(ValueError):
                    verify_checkpoint(root, stage, {"hit": hit}, adapter)
            (path / "adapter_model.safetensors").write_bytes(b"modified")
            with self.assertRaises(ValueError):
                verify_checkpoint(root, "dpo", {"hit": 1}, "sft-A")


if __name__ == "__main__":
    unittest.main()
