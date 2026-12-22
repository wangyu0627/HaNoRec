"""PEFT training and scoring. A merged SFT backbone is the frozen DPO reference."""
from __future__ import annotations

from contextlib import nullcontext
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import random
import uuid

import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from .hars.cache import atomic_json_dump
from .nodo.hooks import disable_gradient_checkpointing_for_nodo, perturb_lora_weights
from .scoring import AnswerBatch, answer_logps, evaluate
from .trainer.dpo import hanorec_dpo_loss


def read_json(path):
    return Path(path).read_text(encoding="utf-8")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def checkpoint_signature(folder):
    return {name: digest(folder / name) for name in ("adapter_config.json", "adapter_model.safetensors")}


def provenance(cfg):
    # Bind each saved adapter to training and validation inputs, never to test labels.
    return dict(dataset=cfg.dataset, hit=cfg.hit, backbone=cfg.mode, model=cfg.model,
                seed=cfg.seed, train=digest(cfg.sft("train")), val=digest(cfg.sft("val")),
                model_fingerprint=cfg.model_fingerprint, image_max_pixels=cfg.image_max_pixels)


def verify_checkpoint(folder, stage, identity, parent=None):
    meta = json.loads(read_json(folder / "best.json"))
    if meta["stage"] != stage or meta["identity"] != identity or meta["sft_parent"] != parent:
        raise ValueError(f"Checkpoint belongs to a different task, model, data or SFT adapter: {folder}")
    saved = folder / f"epoch-{int(meta['epoch'])}"
    if meta["weights"] != checkpoint_signature(saved):
        raise ValueError(f"Adapter files changed: {saved}")
    return saved, meta


def setup():
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local = int(os.environ.get("LOCAL_RANK", 0))
    if torch.cuda.is_available():
        torch.cuda.set_device(local)
        device = torch.device("cuda", local)
    else:
        device = torch.device("cpu")
    if world > 1:
        # Rank zero may be encoding a catalog or evaluating a complete split.
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo",
                                timeout=timedelta(hours=24))
    return rank, world, device


def prepare_model(cfg, stage, train, device, identity):
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import (AutoModelForCausalLM, AutoProcessor, AutoTokenizer,
                              Qwen2_5_VLForConditionalGeneration)
    torch.manual_seed(cfg.seed)
    dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    cls = AutoModelForCausalLM if cfg.text_only else Qwen2_5_VLForConditionalGeneration
    processor = (AutoTokenizer.from_pretrained(cfg.model) if cfg.text_only else
                 AutoProcessor.from_pretrained(cfg.model, max_pixels=cfg.image_max_pixels, use_fast=False))
    base = cls.from_pretrained(cfg.model, torch_dtype=dtype, low_cpu_mem_usage=True).to(device)
    base.config.use_cache = False
    parent = None
    if stage == "dpo":
        sft, meta = verify_checkpoint(cfg.sft_dir, "sft", identity)
        parent = meta["weights"]
        base = PeftModel.from_pretrained(base, str(sft), is_trainable=False).merge_and_unload()
        if any(hasattr(layer, "lora_A") for layer in base.modules()):
            raise RuntimeError("SFT merge left active LoRA layers")
        # PEFT 0.15 retains this attribute on the plain model after unloading.
        if "peft_config" in vars(base):
            del base.peft_config
        print(f"Loaded and merged SFT: {sft}", flush=True)
    if train:
        # Language layers only. The visual backbone stays frozen.
        modules = [name for name, layer in base.named_modules()
                   if isinstance(layer, torch.nn.Linear) and ".layers." in name
                   and "visual" not in name and name.split(".")[-1] in
                   {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}]
        if not modules:
            raise ValueError("No Qwen language layers found")
        model = get_peft_model(base, LoraConfig(
            r=cfg.lora_rank, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
            target_modules=modules, bias="none", task_type="CAUSAL_LM"))
        if stage == "dpo":
            disable_gradient_checkpointing_for_nodo(model)
    else:
        path, meta = verify_checkpoint(cfg.folder(stage), stage, identity, parent)
        model = PeftModel.from_pretrained(base, str(path), is_trainable=False)
        print(f"Evaluating {stage}: {path}", flush=True)
    builder = AnswerBatch(processor, cfg.text_only, cfg.cutoff_len)
    return model, builder, parent


def train_loss(policy, model, rows, builder, stage, cfg, device):
    if stage == "sft":
        pairs = [(row, row["messages"][1]["content"]) for row in rows]
        batch, labels = builder(pairs, device)
        logp, lengths = answer_logps(policy, batch, labels)
        loss = -logp.sum() / lengths.sum()
        return loss, {"loss": loss.detach().item()}

    pairs = [(row, row[key]["content"]) for key in ("chosen", "rejected") for row in rows]
    batch, labels = builder(pairs, device)
    hardness = torch.tensor([row["hardness"] for row in rows], device=device)
    # The adapter is new; disabling it restores the frozen SFT policy, not Qwen base.
    model.eval()
    with torch.no_grad(), model.disable_adapter():
        ref, _ = answer_logps(model, batch, labels)
    model.train()
    with perturb_lora_weights(model, sigma=cfg.hanorec_noise_sigma):
        logp, _ = answer_logps(policy, batch, labels)
    return hanorec_dpo_loss(*logp.chunk(2), *ref.chunk(2), hardness,
                            beta=cfg.pref_beta, beta_floor=cfg.hanorec_beta_floor,
                            mean_rtol=cfg.mean_rtol)


def barrier():
    if dist.is_initialized():
        dist.barrier()


def fit(cfg, stage, rank, world, device):
    folder = cfg.folder(stage)
    identity = provenance(cfg)
    train_path = cfg.sft("train") if stage == "sft" else cfg.hardness
    rows = json.loads(read_json(train_path))
    val = json.loads(read_json(cfg.sft("val"))) if rank == 0 else []
    batch_size = cfg.per_device_train_batch_size
    if stage == "dpo" and batch_size * world < 3:
        raise ValueError("HaRS requires at least 3 global pairs before accumulation")
    if not cfg.text_only and not any(row["images"] for row in rows):
        raise ValueError("No history images. Provide the images directory or explicitly run the LLM.")
    if cfg.train_sample_size is not None:
        rows = random.Random(cfg.seed).sample(rows, min(len(rows), cfg.train_sample_size))
    sampler = DistributedSampler(rows, world, rank, shuffle=True, seed=cfg.seed, drop_last=stage == "dpo")
    loader = DataLoader(rows, batch_size=batch_size, sampler=sampler, collate_fn=list,
                        drop_last=stage == "dpo")
    if not len(loader):
        raise ValueError("Training split too small for this batch size and world size")
    model, builder, parent = prepare_model(cfg, stage, True, device, identity)
    if rank == 0:
        folder.mkdir(parents=True, exist_ok=False)
    barrier()
    policy = (DistributedDataParallel(model, device_ids=[device.index] if device.type == "cuda" else None,
                                      broadcast_buffers=False) if world > 1 else model)
    torch.manual_seed(cfg.seed + rank)
    params = [p for p in policy.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.learning_rate, weight_decay=0.0)
    accum = cfg.gradient_accumulation_steps
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.epochs * math.ceil(len(loader) / accum))
    best, stale = -math.inf, 0
    for epoch in range(1, cfg.epochs + 1):
        policy.train()
        sampler.set_epoch(epoch - 1)
        for i, batch in enumerate(loader):
            window = min(accum, len(loader) - (i // accum) * accum)
            sync = (i + 1) % accum == 0 or i + 1 == len(loader)
            with (policy.no_sync() if world > 1 and not sync else nullcontext()):
                loss, metrics = train_loss(policy, model, batch, builder, stage, cfg, device)
                (loss / window).backward()
            if sync:
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if rank == 0 and (i % 50 == 0 or i + 1 == len(loader)):
                print(json.dumps(dict(stage=stage, epoch=epoch, batch=i+1, **metrics)), flush=True)

        stop = torch.zeros(1, dtype=torch.long, device=device)
        if rank == 0:
            score, _ = evaluate(model, val, builder, cfg.hit, device, cfg.eval_batch_size)
            criterion = score["AUC" if cfg.hit == 1 else "NDCG@3"]
            print(json.dumps({"epoch": epoch, "validation": score}), flush=True)
            with (folder/"history.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(dict(epoch=epoch, validation=score)) + "\n")
            if criterion > best:
                stale, best = 0, criterion
                dest = folder / f"epoch-{epoch}"
                model.save_pretrained(dest, safe_serialization=True)
                atomic_json_dump(dict(epoch=epoch, validation=score, identity=identity, stage=stage,
                                      weights=checkpoint_signature(dest), sft_parent=parent,
                                      train_file_sha256=digest(train_path), world_size=world,
                                      parameters=cfg.serializable()), folder / "best.json")
            else:
                stale += 1
            if cfg.patience and stale >= cfg.patience:
                stop.fill_(1)
        if world > 1:
            dist.broadcast(stop, src=0)
        if stop.item():
            break
    barrier()


def predict(cfg, stage, device):
    identity = provenance(cfg)
    rows = json.loads(read_json(cfg.sft("test")))
    model, builder, parent = prepare_model(cfg, stage, False, device, identity)
    scores, out = evaluate(model, rows, builder, cfg.hit, device, cfg.eval_batch_size)
    best, meta = verify_checkpoint(cfg.folder(stage), stage, identity, parent)
    folder = cfg.run_dir / "results" / f"{stage}-{uuid.uuid4().hex}"
    folder.mkdir(parents=True, exist_ok=False)
    with (folder/"predictions.jsonl").open("x", encoding="utf-8") as f:
        for row, sample in zip(out, rows, strict=True):
            f.write(json.dumps(dict(row, sample_id=sample["sample_id"]), allow_nan=False) + "\n")
    atomic_json_dump(dict(stage=stage, checkpoint=str(best), weights=meta["weights"],
                          sft_parent=parent, test_sha256=digest(cfg.sft("test")),
                          training_parameters=meta["parameters"],
                          train_file_sha256=meta["train_file_sha256"],
                          identity=identity, metrics=scores), folder/"metrics.json")
    print(json.dumps(dict(results=str(folder), **scores)), flush=True)
    return scores
