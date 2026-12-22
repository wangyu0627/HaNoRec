"""Single launcher for paper datasets, training and evaluation."""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys

import yaml

from hanorec.data.preference import prepare_data
from hanorec.hars.cache import directory_fingerprint

ROOT = Path(__file__).resolve().parents[2]


def canonical(path):
    """Make equivalent relative/absolute inputs share one checkpoint identity."""
    return Path(os.path.abspath(Path(path).expanduser())).resolve()


class Run(argparse.Namespace):
    def folder(self, stage):
        return self.sft_dir if stage == "sft" else self.run_dir / "dpo"

    def sft(self, split):
        return self.artifacts / f"{split}-mllm_sft_{self.hit}.json"

    def serializable(self):
        return {k: str(v) if isinstance(v, Path) else v for k, v in vars(self).items()}


def parse(argv=None, *, text_only=False):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=["microlens", "movielens", "netflix"], default="microlens")
    p.add_argument("--hit", type=int, choices=[1, 3], default=1)
    p.add_argument("--training-mode", "--training_mode", choices=["sft", "dpo", "both"], default="both")
    p.add_argument("--do-train", "--do_train", action="store_true")
    p.add_argument("--do-predict", "--do_predict", action="store_true")
    p.add_argument("--text-only", action="store_true", default=text_only)
    p.add_argument("--model", "--model_name", type=Path, help="Local Qwen model directory")
    p.add_argument("--repo-root", type=Path, default=ROOT, help="Root of data, artifacts and checkpoints")
    p.add_argument("--data-dir", type=Path, help="Directory containing titles, images and TSV splits")
    p.add_argument("--interactions", type=Path, help="Original event CSV/TSV with user,item,timestamp")
    p.add_argument("--run-dir", "--output_dir", type=Path)
    p.add_argument("--sft-dir", "--lora_name", type=Path, help="Existing SFT stage directory for DPO")
    p.add_argument("--config", type=Path)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--device-map", default="auto", help="Device map for offline HaRS encoding")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--force-prepare", "--force", action="store_true")
    g.add_argument("--skip-prepare", action="store_true", help="Verify and reuse prepared files")
    p.add_argument("--train-sample-size", "--train_sample_size", type=int)
    for key in ("seed", "top_k", "epochs", "eval_batch_size", "per_device_train_batch_size",
                "gradient_accumulation_steps", "patience", "cutoff_len", "image_max_pixels"):
        p.add_argument("--" + key.replace("_", "-"), type=int)
    for key in ("learning_rate", "pref_beta", "mean_rtol", "hanorec_noise_sigma"):
        p.add_argument("--" + key.replace("_", "-"), type=float)
    cfg = p.parse_args(argv, namespace=Run())
    if not (cfg.do_train or cfg.do_predict or cfg.prepare_only):
        cfg.do_train = True
    if cfg.prepare_only and (cfg.do_predict or cfg.do_train):
        p.error("--prepare-only cannot run training or evaluation")
    if cfg.training_mode == "sft" and cfg.sft_dir and cfg.do_train:
        p.error("Use --run-dir for training a new SFT. --sft-dir selects an existing adapter.")
    cfg.mode = "llm" if cfg.text_only else "mllm"
    cfg.repo_root = canonical(cfg.repo_root)
    cfg.config = cfg.config or ROOT / "configs/hanorec" / f"{cfg.dataset}_hit{cfg.hit}.yaml"
    values = yaml.safe_load(cfg.config.read_text(encoding="utf-8"))
    if (values.pop("dataset"), values.pop("hit")) != (cfg.dataset, cfg.hit):
        p.error("--config does not match the requested dataset and task")
    default_epochs = values.pop("epochs")[cfg.mode]
    cfg.epochs = default_epochs if cfg.epochs is None else cfg.epochs
    defaults = {"top_k", "seed", "patience", "learning_rate", "cutoff_len", "image_max_pixels",
                "gradient_accumulation_steps", "per_device_train_batch_size", "eval_batch_size",
                "lora_rank", "lora_alpha", "lora_dropout", "pref_beta", "hanorec_beta_floor",
                "hanorec_noise_sigma", "mean_rtol"}
    if set(values) != defaults:
        p.error(f"Missing or unexpected config keys: {sorted(set(values) ^ defaults)}")
    for key, value in values.items():
        if getattr(cfg, key, None) is None:
            setattr(cfg, key, value)
    for key in ("top_k", "epochs", "learning_rate", "per_device_train_batch_size", "eval_batch_size",
                "gradient_accumulation_steps", "cutoff_len", "image_max_pixels", "pref_beta",
                "hanorec_beta_floor", "lora_rank", "lora_alpha"):
        if getattr(cfg, key) <= 0:
            p.error(f"{key} must be positive")
    if cfg.patience < 0 or not 0 <= cfg.mean_rtol <= 1 or cfg.hanorec_noise_sigma < 0:
        p.error("Invalid patience, mean_rtol or noise sigma")
    if cfg.train_sample_size is not None and cfg.train_sample_size < 1:
        p.error("--train-sample-size must be positive")
    name = "Qwen-2.5-3B-Instruct" if cfg.text_only else "Qwen-2.5-VL-3B-Instruct"
    cfg.model = str(canonical(cfg.model or cfg.repo_root / name))
    cfg.data_dir = canonical(cfg.data_dir or cfg.repo_root / "data" / cfg.dataset)
    cfg.artifacts = cfg.repo_root / "artifacts" / "hanorec" / cfg.dataset
    cfg.hardness = cfg.artifacts / f"train-{cfg.mode}_hanorec_{cfg.hit}.json"
    cfg.run_dir = canonical(cfg.run_dir or cfg.repo_root / "checkpoints" / cfg.dataset /
                            f"{cfg.mode}_hit{cfg.hit}")
    cfg.sft_dir = canonical(cfg.sft_dir or cfg.run_dir / "sft")
    if cfg.interactions:
        cfg.interactions = canonical(cfg.interactions)
    return cfg


def stages(cfg):
    return ("sft", "dpo") if cfg.training_mode == "both" else (cfg.training_mode,)


def hardness_command(cfg):
    cmd = [sys.executable, "-m", "hanorec.cli.build_hardness", "--dataset", cfg.dataset,
           "--hit", str(cfg.hit), "--top-k", str(cfg.top_k), "--model", cfg.model,
           "--repo-root", str(cfg.repo_root), "--data-dir", str(cfg.data_dir),
           "--device-map", cfg.device_map, "--seed", str(cfg.seed)]
    if cfg.text_only:
        cmd.append("--text-only")
    if cfg.force_prepare:
        cmd.append("--force")
    if cfg.skip_prepare:
        cmd.append("--validate-only")
    return cmd


def prepare(cfg):
    reports = prepare_data(dataset=cfg.dataset, repo_root=cfg.repo_root, data_dir=cfg.data_dir,
                           hits=(cfg.hit,), seed=cfg.seed, interactions=cfg.interactions,
                           force=cfg.force_prepare, validate_only=cfg.skip_prepare)
    for report in reports:
        print(json.dumps(report, ensure_ascii=False), flush=True)
    if (cfg.do_train or cfg.prepare_only) and "dpo" in stages(cfg):
        subprocess.run(hardness_command(cfg), cwd=ROOT, check=True)


def main(argv=None, *, text_only=False):
    cfg = parse(argv, text_only=text_only)
    if cfg.dry_run:
        print(json.dumps(dict(config=cfg.serializable(), stages=stages(cfg),
                              prediction_stage=stages(cfg)[-1] if cfg.do_predict else None,
                              hardness=hardness_command(cfg) if "dpo" in stages(cfg) else None),
                         indent=2, ensure_ascii=False))
        return
    if cfg.dataset == "netflix" and not cfg.interactions:
        raise SystemExit("Netflix requires --interactions with user,item,timestamp. ID-sorted TSV is unsafe.")
    if cfg.do_train:
        for stage in stages(cfg):
            if cfg.folder(stage).exists():
                raise FileExistsError(f"Stage already exists: {cfg.folder(stage)}. Use a fresh --run-dir.")
        if cfg.training_mode == "dpo" and not (cfg.sft_dir / "best.json").is_file():
            raise FileNotFoundError("DPO needs a trained SFT. Use --training-mode both or --sft-dir.")
    if not Path(cfg.model).is_dir() and not (cfg.prepare_only and cfg.training_mode == "sft"):
        raise FileNotFoundError(f"Set --model to a local Qwen checkpoint. Not found: {cfg.model}")

    import torch
    from hanorec.engine import barrier, fit, predict, setup
    rank, world, device = setup()
    try:
        if rank == 0:
            prepare(cfg)
        barrier()
        if cfg.prepare_only:
            return
        cfg.model_fingerprint = directory_fingerprint(cfg.model)
        if cfg.do_train:
            for stage in stages(cfg):
                fit(cfg, stage, rank, world, device)
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        if cfg.do_predict and rank == 0:
            predict(cfg, stages(cfg)[-1], device)
        barrier()
    finally:
        if world > 1:
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
