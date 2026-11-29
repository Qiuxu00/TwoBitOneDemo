"""Candidate 2: BF16 low-rank updates *inside* the W2 quantizer.

The continuous range reference remains frozen WH. Only the value quantized
changes to WH + (alpha/rank) UV. The inference export has the exact candidate-1
format and contains no low-rank branch. Original candidate-1 code is untouched.
"""
from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import torch
from torch import nn
from torch.optim import Optimizer
from torch.utils.checkpoint import checkpoint

from .grouped_quantizer import (FORMAT, MIN_SCALE, GroupedQuantLinear, _group_size, fixed_hadamard, pack_2bit, round_ste, unpack_2bit)


def affine_quantize_fixed_reference(values: torch.Tensor, reference: torch.Tensor,
                                    logits: torch.Tensor, *, ste: bool = True):
    """Same candidate-1 affine semantics, separate values and range source."""
    values, reference = values.float(), reference.float()
    ratios = logits.float().sigmoid()
    low = reference.amin(dim=-1, keepdim=True).clamp(max=0) * ratios[..., 0:1]
    high = reference.amax(dim=-1, keepdim=True).clamp(min=0) * ratios[..., 1:2]
    clipped = values.clamp(min=low, max=high)
    scale = ((high - low) / 3).clamp_min(MIN_SCALE).to(torch.bfloat16).float()
    rounding = round_ste if ste else torch.round
    zero = rounding(-low / scale).clamp(0, 3)
    codes = (rounding(clipped / scale) + zero).clamp(0, 3)
    return codes, scale, zero


class LowRankGroupedQuantLinear(GroupedQuantLinear):
    """Frozen original W plus removable, quantization-internal BF16 U/V."""

    def __init__(self, linear: nn.Linear, *, rank: int = 8, alpha: float = 8.0,
                 seed: int = 7, **kwargs: Any):
        super().__init__(linear, **kwargs)
        if self.w_bits != 2 or self.a_bits != 2:
            raise ValueError("candidate 2 must retain W2A2")
        if rank <= 0 or not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("rank and alpha must be positive")
        self.rank, self.alpha = int(rank), float(alpha)
        self.lowrank_scale = self.alpha / self.rank
        device = self.weight_reference.device
        # A dedicated CPU generator makes initialization deterministic without
        # changing the trainer's sample-order RNG or depending on GPU RNG.
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        v = torch.empty((self.rank, self.in_features), dtype=torch.float32)
        v.uniform_(-1 / math.sqrt(self.in_features), 1 / math.sqrt(self.in_features), generator=generator)
        self.lowrank_U = nn.Parameter(torch.zeros((self.out_features, self.rank), device=device, dtype=torch.bfloat16))
        self.lowrank_V = nn.Parameter(v.to(device=device, dtype=torch.bfloat16))
        self.set_arm("L")

    def set_arm(self, arm: str, joint: bool = False) -> None:
        """C: clip only; L: low-rank only; LC: staged low-rank + clipping.

        LC with joint=False performs the low-rank-only warm-up. Parameters
        remain the same objects so optimizer groups can be created once.
        """
        if arm not in {"C", "L", "LC"}:
            raise ValueError("arm must be C, L, or LC")
        self.arm, self.joint = arm, bool(joint)
        learn_lowrank = arm != "C"
        learn_clips = arm == "C" or (arm == "LC" and joint)
        for parameter in (self.lowrank_U, self.lowrank_V):
            parameter.requires_grad_(learn_lowrank)
            if not learn_lowrank:
                parameter.grad = None
        for parameter in (self.weight_clip_logits, self.activation_clip_logits):
            parameter.requires_grad_(learn_clips)
            if not learn_clips:
                parameter.grad = None

    def lowrank_parameters(self) -> Iterable[nn.Parameter]:
        return (p for p in (self.lowrank_U, self.lowrank_V) if p.requires_grad)

    def quantizer_parameters(self) -> Iterable[nn.Parameter]:
        # The base implementation iterates all parameters; here U/V must not
        # accidentally receive the clipping learning rate or appear twice.
        return (p for p in (self.weight_clip_logits, self.activation_clip_logits) if p.requires_grad)

    def _construct_weight_rows(self, reference: torch.Tensor, u: torch.Tensor,
                               v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Disable autocast even if the caller uses it: FP32 delta and addition
        # are contractual, whereas the persistent trainable factors stay BF16.
        with torch.autocast(device_type=reference.device.type, enabled=False):
            transformed = fixed_hadamard(reference, self.hadamard_size)
            delta = (u.float() @ v.float()) * self.lowrank_scale
            return transformed, transformed + delta

    def _weight_components(self, reference: torch.Tensor, logits: torch.Tensor,
                           u: torch.Tensor, v: torch.Tensor, *, ste: bool = True):
        transformed, effective = self._construct_weight_rows(reference, u, v)
        size = _group_size(self.in_features, self.w_group_size)
        shape = (reference.shape[0], self.in_features // size, size)
        return affine_quantize_fixed_reference(effective.reshape(shape), transformed.reshape(shape),
                                               logits[:, None, :], ste=ste)

    def _lowrank_quantize_rows(self, reference: torch.Tensor, logits: torch.Tensor,
                              u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        codes, scale, zero = self._weight_components(reference, logits, u, v)
        return ((codes - zero) * scale).reshape(reference.shape).to(torch.bfloat16)

    def quantized_weight(self) -> torch.Tensor:
        chunks = []
        for start in range(0, self.out_features, self.row_chunk):
            end = min(start + self.row_chunk, self.out_features)
            args = (self.weight_reference[start:end], self.weight_clip_logits[start:end],
                    self.lowrank_U[start:end], self.lowrank_V)
            needs_grad = any(t.requires_grad for t in args)
            if self.checkpoint_quantization and torch.is_grad_enabled() and needs_grad:
                value = checkpoint(self._lowrank_quantize_rows, *args, use_reentrant=False)
            else:
                value = self._lowrank_quantize_rows(*args)
            chunks.append(value)
        return torch.cat(chunks, dim=0)

    @torch.no_grad()
    def export_record(self) -> dict[str, Any]:
        # Do not call parent's export_record: it intentionally quantizes WH
        # only. Use precisely the same value construction as this forward.
        record: dict[str, Any] = {
            "format": FORMAT,
            "in_features": self.in_features, "out_features": self.out_features,
            "w_bits": self.w_bits, "a_bits": self.a_bits,
            "w_group_size": self.w_group_size, "a_group_size": self.a_group_size,
            "hadamard_size": self.hadamard_size,
            "transform": "xH_WH_normalized_sylvester" if self.hadamard_size else "identity",
            "rounding": "nearest_even", "scale_dtype": "bfloat16", "compute_dtype": "bfloat16",
            "zero_point_dtype": "uint2", "packing": "4_unsigned_codes_per_uint8_lsb_first",
            "min_scale_before_bf16": MIN_SCALE,
            "activation_clip_logits": self.activation_clip_logits.detach().float().cpu().clone(),
            "bias": None if self.bias is None else self.bias.detach().cpu().clone(),
        }
        all_codes, all_scales, all_zeros = [], [], []
        for start in range(0, self.out_features, self.row_chunk):
            end = min(start + self.row_chunk, self.out_features)
            codes, scale, zero = self._weight_components(
                self.weight_reference[start:end], self.weight_clip_logits[start:end],
                self.lowrank_U[start:end], self.lowrank_V, ste=False)
            all_codes.append(codes.to(torch.uint8).cpu())
            all_scales.append(scale.squeeze(-1).to(torch.bfloat16).cpu())
            all_zeros.append(zero.squeeze(-1).to(torch.uint8).cpu())
        size = _group_size(self.in_features, self.w_group_size)
        record.update({
            "weight_codes_packed": pack_2bit(torch.cat(all_codes)),
            "weight_scales": torch.cat(all_scales),
            "weight_zeros_packed": pack_2bit(torch.cat(all_zeros)),
            "weight_shape": (self.out_features, self.in_features),
            "weight_group_shape": (self.out_features, self.in_features // size),
        })
        return record

    @torch.no_grad()
    def lowrank_snapshot(self) -> dict[str, torch.Tensor]:
        return {name: getattr(self, name).detach().cpu().clone() for name in ("lowrank_U", "lowrank_V")}

    @torch.no_grad()
    def lowrank_diagnostics(self, snapshot: dict[str, torch.Tensor] | None = None,
                            base_record: dict[str, Any] | None = None) -> dict[str, Any]:
        """Chunked read-only diagnostics; no permanent full delta allocation."""
        reference_sq = delta_sq = 0.0
        clipped_count = changed_codes = 0
        occupancy = torch.zeros(4, dtype=torch.int64)
        total = self.out_features * self.in_features
        size = _group_size(self.in_features, self.w_group_size)
        if base_record is not None:
            if (base_record["in_features"], base_record["out_features"]) != (self.in_features, self.out_features):
                raise ValueError("base record shape mismatch")
        for start in range(0, self.out_features, self.row_chunk):
            end = min(start + self.row_chunk, self.out_features)
            transformed, effective = self._construct_weight_rows(
                self.weight_reference[start:end], self.lowrank_U[start:end], self.lowrank_V)
            reference_sq += transformed.square().sum().item()
            delta_sq += (effective - transformed).square().sum().item()
            shape = (end - start, self.in_features // size, size)
            reference, values = transformed.reshape(shape), effective.reshape(shape)
            logits = self.weight_clip_logits[start:end, None, :]
            ratios = logits.sigmoid()
            low = reference.amin(-1, keepdim=True).clamp(max=0) * ratios[..., 0:1]
            high = reference.amax(-1, keepdim=True).clamp(min=0) * ratios[..., 1:2]
            clipped_count += ((values < low) | (values > high)).sum().item()
            codes, _, _ = affine_quantize_fixed_reference(values, reference, logits, ste=False)
            codes = codes.to(device="cpu", dtype=torch.uint8).reshape(-1)
            occupancy += torch.bincount(codes.long(), minlength=4)
            if base_record is not None:
                offset, count = start * self.in_features, codes.numel()
                first_byte, last_byte = offset // 4, (offset + count + 3) // 4
                packed = base_record["weight_codes_packed"][first_byte:last_byte].cpu()
                # Keep this valid even for non-multiple-of-four test widths.
                base = unpack_2bit(packed, packed.numel() * 4)[offset % 4:offset % 4 + count]
                changed_codes += (codes != base).sum().item()
        result: dict[str, Any] = {
            "rank": self.rank, "alpha": self.alpha, "arm": self.arm, "joint": self.joint,
            "relative_delta_norm": math.sqrt(delta_sq / max(reference_sq, 1e-30)),
            "code_occupancy": (occupancy.double() / total).tolist(),
            "clipped_fraction": clipped_count / total,
            "code_change_fraction": None if base_record is None else changed_codes / total,
        }
        for name in ("lowrank_U", "lowrank_V"):
            parameter = getattr(self, name)
            result[name + "_norm"] = parameter.float().norm().item()
            result[name + "_grad_norm"] = None if parameter.grad is None else parameter.grad.float().norm().item()
            result[name + "_dtype"] = str(parameter.dtype)
            if snapshot is not None:
                now = parameter.detach().float().cpu()
                old = snapshot[name].float().cpu()
                result[name + "_change_norm"] = (now - old).norm().item()
                result[name + "_changed_fraction"] = (now != old).float().mean().item()
        return result


class FP32StateAdam(Optimizer):
    """Adam with BF16/FP32 parameters, explicit FP32 moments, no master W.

    Only the per-step arithmetic uses a temporary FP32 parameter value; it is
    immediately rounded back into the *same* BF16 parameter. Consequently
    very small BF16 updates can vanish, which the trainer must monitor.
    """

    def __init__(self, params, lr: float = 1e-4, betas=(.9, .999), eps: float = 1e-8,
                 weight_decay: float = 0.0):
        if lr < 0 or eps < 0 or weight_decay < 0 or not all(0 <= b < 1 for b in betas):
            raise ValueError("invalid Adam hyperparameters")
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                if parameter.grad.is_sparse:
                    raise RuntimeError("FP32StateAdam does not support sparse gradients")
                if parameter.dtype not in (torch.bfloat16, torch.float32):
                    raise TypeError("candidate 2 optimizer expects BF16 or FP32 parameters")
                grad = parameter.grad.detach().float()
                state = self.state[parameter]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(parameter, dtype=torch.float32)
                    state["exp_avg_sq"] = torch.zeros_like(parameter, dtype=torch.float32)
                state["step"] += 1
                if group["weight_decay"]:
                    grad = grad.add(parameter.float(), alpha=group["weight_decay"])
                first, second = state["exp_avg"], state["exp_avg_sq"]
                first.mul_(beta1).add_(grad, alpha=1 - beta1)
                second.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                correction1 = 1 - beta1 ** state["step"]
                correction2 = 1 - beta2 ** state["step"]
                denominator = second.sqrt().div_(math.sqrt(correction2)).add_(group["eps"])
                updated = parameter.float().addcdiv(first, denominator, value=-group["lr"] / correction1)
                parameter.copy_(updated)
        return loss

    def load_state_dict(self, state_dict):
        # torch Optimizer normally casts moment tensors to parameter dtype.
        # Restore from the original FP32 archive to avoid BF16 truncation.
        super().load_state_dict(state_dict)
        for saved_group, group in zip(state_dict["param_groups"], self.param_groups):
            for saved_id, parameter in zip(saved_group["params"], group["params"]):
                saved = state_dict["state"].get(saved_id)
                if saved:
                    self.state[parameter]["step"] = int(saved["step"])
                    for name in ("exp_avg", "exp_avg_sq"):
                        self.state[parameter][name] = saved[name].detach().to(device=parameter.device, dtype=torch.float32).clone()


BF16AdamFP32 = FP32StateAdam
