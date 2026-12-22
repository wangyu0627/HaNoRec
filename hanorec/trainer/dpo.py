"""HaNoRec DPO for PyTorch. Inputs are summed response-token log probabilities."""

from __future__ import annotations

import math

import torch
import torch.distributed as dist
import torch.nn.functional as F


def _responsiveness(
    gaps: torch.Tensor, eps: float = 1e-8, mean_rtol: float = 0.0
) -> torch.Tensor:
    """Equation (8), dropping exactly one maximum and one minimum globally.

    Default to the original mean-absolute-gap fallback at near-zero means.
    Optionally smooth the transition when positive and negative gaps cancel.
    Outside that narrow interval the signed normalization is unchanged.
    """
    gaps = gaps.double()
    mean = gaps.mean()
    fallback = gaps.abs().mean().clamp_min(eps)
    if mean_rtol == 0:
        normalized = gaps / torch.where(mean.abs() > eps, mean, fallback)
    else:
        # Interpolate the reciprocal between 1/fallback at zero and 1/mean
        # at either edge of the protected interval, without dividing by zero.
        scale = torch.maximum(mean.abs(), (mean_rtol * fallback).clamp_min(eps))
        ratio = mean / scale
        normalized = (gaps / scale) * ratio + (gaps / fallback) * (1 - ratio.abs())
    trimmed = normalized.sort().values[1:-1]
    return (torch.sigmoid(trimmed.mean()) / torch.sigmoid(normalized.mean()))


def _gather_pairs(
    local: torch.Tensor, group: dist.ProcessGroup | None
) -> tuple[torch.Tensor, int]:
    """Gather detached per-pair values, padding uneven final batches across DDP ranks."""
    if not dist.is_available() or not dist.is_initialized():
        if group is not None:
            raise RuntimeError("A process group requires initialized torch.distributed")
        return local, 1
    world_size = dist.get_world_size(group)
    if world_size == 1:
        return local, 1
    size = local.new_tensor([len(local)], dtype=torch.long)
    sizes = [torch.empty_like(size) for _ in range(world_size)]
    dist.all_gather(sizes, size, group=group)
    counts = torch.cat(sizes).tolist()
    if min(counts) == 0:
        raise ValueError("Each worker needs at least one preference pair")
    padded = F.pad(local, (0, 0, 0, max(counts) - len(local)))
    gathered = [torch.empty_like(padded) for _ in range(world_size)]
    dist.all_gather(gathered, padded, group=group)
    return torch.cat([rows[:n] for rows, n in zip(gathered, counts, strict=True)]), world_size


def hanorec_dpo_loss(
    policy_chosen: torch.Tensor,
    policy_rejected: torch.Tensor,
    ref_chosen: torch.Tensor,
    ref_rejected: torch.Tensor,
    hardness: torch.Tensor,
    *,
    beta: float = 0.1,
    beta_floor: float = 1e-6,
    group: dist.ProcessGroup | None = None,
    eps: float = 1e-8,
    mean_rtol: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Return the global mean loss and metrics for equations (7), (8), (11), (12).

    Pass five aligned 1-D tensors. Only the two policy log probabilities receive
    gradients. Call once per microbatch on all ranks. With torch.distributed
    initialized, assumes standard DDP gradient averaging. At least three pairs
    are required globally, before gradient accumulation.

    mean_rtol=0 reproduces the reference implementation. A positive mean_rtol
    (e.g. 0.05) protects batches whose mean is tiny relative to the mean
    absolute gap. Report this choice when comparing with the paper.
    """
    inputs = (policy_chosen, policy_rejected, ref_chosen, ref_rejected, hardness)
    if any(t.ndim != 1 or t.shape != policy_chosen.shape for t in inputs):
        raise ValueError("Expected five aligned one-dimensional tensors")
    if not all(math.isfinite(x) and x > 0 for x in (beta, beta_floor, eps)):
        raise ValueError("beta, beta_floor and eps must be finite and positive")
    if not 0 <= mean_rtol <= 1:
        raise ValueError("mean_rtol must be between 0 and 1")

    # Form differences in at least fp32, even under bf16 autocast.
    dtype = torch.float64 if any(t.dtype == torch.float64 for t in inputs) else torch.float32
    device = policy_chosen.device
    chosen = policy_chosen.to(dtype) - ref_chosen.detach().to(device=device, dtype=dtype)
    rejected = policy_rejected.to(device=device, dtype=dtype) - ref_rejected.detach().to(
        device=device, dtype=dtype
    )
    weights = hardness.detach().to(device=device, dtype=dtype)
    with torch.no_grad():
        pairs, world_size = _gather_pairs(torch.stack([chosen, rejected, weights], dim=1), group)
        count = len(pairs)
        if count < 3:
            raise ValueError("HaNoRec Eq. (8) requires at least 3 global preference pairs")
        positive, negative, global_weights = pairs.unbind(1)
        if not torch.isfinite(pairs).all() or (global_weights <= 0).any():
            raise ValueError("Log probabilities must be finite and hardness finite and positive")
        gaps = positive - negative
        eta = _responsiveness(beta * gaps, eps, mean_rtol).to(dtype)
        per_pair_beta = (beta * eta * weights).clamp_min(beta_floor)
        margins = gaps * (beta * eta * global_weights).clamp_min(beta_floor)
        global_mean = F.softplus(-margins).mean()
        if not torch.isfinite(global_mean):
            raise FloatingPointError("Non-finite HaNoRec loss")
        metrics = {
            "loss": global_mean.item(),
            "beta": (beta * eta * global_weights).clamp_min(beta_floor).mean().item(),
            "hardness": global_weights.mean().item(),
            "responsiveness": eta.item(),
            "reward_accuracy": (margins > 0).float().mean().item(),
            "reward_margin": margins.mean().item(),
        }

    # DDP divides summed gradients by world_size. This scaling gives each pair
    # equal weight even when workers hold different numbers of examples.
    local_sum = F.softplus(-per_pair_beta * (chosen - rejected)).sum()
    loss = global_mean + (local_sum - local_sum.detach()) * (world_size / count)
    return loss, metrics
