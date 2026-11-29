"""Independent LS copy: retain the learned W2 base and support actual A4.

L  = low rank only; S = independent W group scale only; LS = both.
LC = low rank plus the OLD per-output-row W clipping parameters.
Activation clipping is frozen in EVERY arm; actual A2/A4 scales remain dynamic.
The original BF16 W is frozen. Export is exactly the candidate-1 packed format,
without an adapter branch, additional scales, or training-only metadata.
"""
from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .grouped_quantizer import (FORMAT, MIN_SCALE, GroupedQuantLinear, _group_size, fixed_hadamard, pack_codes, round_ste, unpack_codes)
from .lowrank_quantizer import FP32StateAdam, affine_quantize_fixed_reference


class GroupScaleLowRankQuantLinear(GroupedQuantLinear):
    """Initialize from the candidate-1 ORIGINAL W and learned clipping state.

    Either pass both base_*_clip_logits at construction, or call
    initialize_from_base BEFORE creating the optimizer. A packed record alone
    cannot recover the original clipping endpoints or frozen BF16 W.
    """

    def __init__(self, linear: nn.Linear, *, arm: str = "L", rank: int = 8,
                 alpha: float = 8.0, seed: int = 7,
                 base_weight_clip_logits: torch.Tensor | None = None,
                 base_activation_clip_logits: torch.Tensor | None = None,
                 **kwargs: Any):
        super().__init__(linear, **kwargs)
        if self.w_bits not in (2, 4) or self.a_bits not in (2, 4):
            raise ValueError("Grouped LS requires W2/4 and A2/4")
        if rank != 8 or not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("H1 keeps rank=8 and requires finite positive alpha")
        if (base_weight_clip_logits is None) != (base_activation_clip_logits is None):
            raise ValueError("Supply both inherited W and A clip tensors")
        self.rank, self.alpha = rank, float(alpha)
        self.lowrank_scale = self.alpha / self.rank
        device = self.weight_reference.device
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        v = torch.empty((rank, self.in_features), dtype=torch.float32)
        v.uniform_(-1 / math.sqrt(self.in_features), 1 / math.sqrt(self.in_features), generator=generator)
        self.lowrank_U = nn.Parameter(torch.zeros(self.out_features, rank, device=device, dtype=torch.bfloat16))
        self.lowrank_V = nn.Parameter(v.to(device=device, dtype=torch.bfloat16))
        size = _group_size(self.in_features, self.w_group_size)
        shape = (self.out_features, self.in_features // size, 1)
        self.log_scale_delta = nn.Parameter(torch.zeros(shape, device=device, dtype=torch.float32))
        self.register_buffer("base_scale", torch.empty(shape, device=device, dtype=torch.bfloat16))
        self.register_buffer("base_low", torch.empty(shape, device=device, dtype=torch.float32))
        self.register_buffer("base_high", torch.empty(shape, device=device, dtype=torch.float32))
        self.register_buffer("base_zero", torch.empty(shape, device=device, dtype=torch.uint8))
        self.initialize_from_base(
            self.weight_clip_logits.detach() if base_weight_clip_logits is None else base_weight_clip_logits,
            self.activation_clip_logits.detach() if base_activation_clip_logits is None else base_activation_clip_logits)
        self.set_arm(arm)

    @torch.no_grad()
    def initialize_from_base(self, weight_clip_logits: torch.Tensor,
                             activation_clip_logits: torch.Tensor,
                             base_record: dict[str, Any] | None = None) -> None:
        """Install inherited clips and capture immutable per-group references.

        Original trainable parameter objects are retained. Reinitialization
        after a low-rank/scale update is rejected to prevent stale optimizer use.
        """
        if torch.count_nonzero(self.lowrank_U) or torch.count_nonzero(self.log_scale_delta):
            raise RuntimeError("Cannot reset the base after low-rank or scale updates")
        if weight_clip_logits.shape != self.weight_clip_logits.shape or activation_clip_logits.shape != (2,):
            raise ValueError("Inherited clipping tensor shape mismatch")
        if not torch.isfinite(weight_clip_logits).all() or not torch.isfinite(activation_clip_logits).all():
            raise ValueError("Inherited clipping tensors must be finite")
        self.weight_clip_logits.copy_(weight_clip_logits)
        self.activation_clip_logits.copy_(activation_clip_logits)
        size = _group_size(self.in_features, self.w_group_size)
        for start in range(0, self.out_features, self.row_chunk):
            end = min(start + self.row_chunk, self.out_features)
            reference = fixed_hadamard(self.weight_reference[start:end], self.hadamard_size)
            grouped = reference.reshape(end - start, self.in_features // size, size)
            ratios = self.weight_clip_logits[start:end, None, :].sigmoid()
            low = grouped.amin(-1, keepdim=True).clamp(max=0) * ratios[..., 0:1]
            high = grouped.amax(-1, keepdim=True).clamp(min=0) * ratios[..., 1:2]
            scale = ((high - low) / ((1 << self.w_bits) - 1)).clamp_min(MIN_SCALE).to(torch.bfloat16)
            self.base_low[start:end].copy_(low)
            self.base_high[start:end].copy_(high)
            self.base_scale[start:end].copy_(scale)
            self.base_zero[start:end].copy_(torch.round(-low / scale.float()).clamp(0, (1 << self.w_bits) - 1).to(torch.uint8))
        if base_record is not None:
            actual = self.export_record()
            for key in actual:
                expected = base_record[key]
                if torch.is_tensor(expected):
                    if actual[key].dtype != expected.dtype or not torch.equal(actual[key].cpu(), expected.cpu()):
                        raise AssertionError(f"Inherited deployment mismatch: {key}")
                elif actual[key] != expected:
                    raise AssertionError(f"Inherited deployment metadata mismatch: {key}")

    def set_arm(self, arm: str, joint: bool = True) -> None:
        """LC means simultaneous W clipping + low rank, never A clipping.

        No warm-up is implicit. joint=False is rejected for LC because it
        silently changes the advertised contrast into L.
        """
        if arm not in {"L", "S", "LS", "LC"}:
            raise ValueError("H1 arm must be L, S, LS, or LC")
        if arm == "LC" and self.w_bits != 2:
            raise ValueError("The inherited LC implementation is only defined for W2")
        if arm == "LC" and not joint:
            raise ValueError("H1 LC has no implicit low-rank-only warm-up")
        self.arm, self.joint = arm, arm in {"LS", "LC"}
        for parameter, enabled in (
            (self.lowrank_U, arm != "S"), (self.lowrank_V, arm != "S"),
            (self.log_scale_delta, arm in {"S", "LS"}),
            (self.weight_clip_logits, arm == "LC"), (self.activation_clip_logits, False),
        ):
            parameter.requires_grad_(enabled)
            if not enabled:
                parameter.grad = None

    def lowrank_parameters(self) -> Iterable[nn.Parameter]:
        return (p for p in (self.lowrank_U, self.lowrank_V) if p.requires_grad)

    def scale_parameters(self) -> Iterable[nn.Parameter]:
        return (p for p in (self.log_scale_delta,) if p.requires_grad)

    def quantizer_parameters(self) -> Iterable[nn.Parameter]:
        """Excludes low-rank factors and always-frozen A clipping."""
        return (p for p in (self.log_scale_delta, self.weight_clip_logits) if p.requires_grad)

    def _construct_weight_rows(self, reference, u, v):
        with torch.autocast(device_type=reference.device.type, enabled=False):
            transformed = fixed_hadamard(reference, self.hadamard_size)
            effective = transformed if self.arm == "S" else transformed + (u.float() @ v.float()) * self.lowrank_scale
        return transformed, effective

    def _components(self, reference, logits, u, v, log_delta, base_scale, base_low,
                    base_high, base_zero, *, ste=True):
        transformed, effective = self._construct_weight_rows(reference, u, v)
        size = _group_size(self.in_features, self.w_group_size)
        shape = (reference.shape[0], self.in_features // size, size)
        values, grouped_reference = effective.reshape(shape), transformed.reshape(shape)
        if self.arm == "LC":
            codes, scale, zero = affine_quantize_fixed_reference(values, grouped_reference, logits[:, None, :], ste=ste)
            ratios = logits[:, None, :].float().sigmoid()
            low = grouped_reference.amin(-1, keepdim=True).clamp(max=0) * ratios[..., 0:1]
            high = grouped_reference.amax(-1, keepdim=True).clamp(min=0) * ratios[..., 1:2]
        else:
            scale = base_scale.float()
            if self.arm in {"S", "LS"}:
                scale = (scale * log_delta.float().exp()).clamp_min(MIN_SCALE).to(torch.bfloat16).float()
            # Preserve inherited endpoints exactly at delta=0. Rounding them
            # to code endpoints instead would already change candidate-1 codes.
            ratio = scale / base_scale.float()
            low, high = base_low * ratio, base_high * ratio
            zero = base_zero.float()
            rounding = round_ste if ste else torch.round
            codes = (rounding(values.clamp(min=low, max=high) / scale) + zero).clamp(0, (1 << self.w_bits) - 1)
        return codes, scale, zero, low, high, values, transformed

    def _row_args(self, start, end):
        return (self.weight_reference[start:end], self.weight_clip_logits[start:end],
                self.lowrank_U[start:end], self.lowrank_V, self.log_scale_delta[start:end],
                self.base_scale[start:end], self.base_low[start:end], self.base_high[start:end],
                self.base_zero[start:end])

    def _quantize_rows(self, *args):
        codes, scale, zero, *_ = self._components(*args)
        return ((codes - zero) * scale).reshape_as(args[0]).to(torch.bfloat16)

    def quantized_weight(self):
        chunks = []
        for start in range(0, self.out_features, self.row_chunk):
            args = self._row_args(start, min(start + self.row_chunk, self.out_features))
            if self.checkpoint_quantization and torch.is_grad_enabled() and any(t.requires_grad for t in args):
                chunks.append(checkpoint(self._quantize_rows, *args, use_reentrant=False))
            else:
                chunks.append(self._quantize_rows(*args))
        return torch.cat(chunks, dim=0)

    @torch.no_grad()
    def export_record(self) -> dict[str, Any]:
        record = dict(
            format=FORMAT, in_features=self.in_features, out_features=self.out_features,
            w_bits=self.w_bits, a_bits=self.a_bits, w_group_size=self.w_group_size,
            a_group_size=self.a_group_size, hadamard_size=self.hadamard_size,
            transform="xH_WH_normalized_sylvester" if self.hadamard_size else "identity",
            rounding="nearest_even", scale_dtype="bfloat16", compute_dtype="bfloat16",
            zero_point_dtype=f"uint{self.w_bits}", packing=f"{8 // self.w_bits}_unsigned_codes_per_uint8_lsb_first",
            min_scale_before_bf16=MIN_SCALE,
            activation_clip_logits=self.activation_clip_logits.detach().float().cpu().clone(),
            bias=None if self.bias is None else self.bias.detach().cpu().clone())
        all_codes, all_scales, all_zeros = [], [], []
        for start in range(0, self.out_features, self.row_chunk):
            args = self._row_args(start, min(start + self.row_chunk, self.out_features))
            codes, scale, zero, *_ = self._components(*args, ste=False)
            if not torch.isfinite(scale).all() or not torch.isfinite(codes).all():
                raise FloatingPointError("Cannot export nonfinite quantized values")
            all_codes.append(codes.to(torch.uint8).cpu())
            all_scales.append(scale.squeeze(-1).to(torch.bfloat16).cpu())
            all_zeros.append(zero.squeeze(-1).to(torch.uint8).cpu())
        size = _group_size(self.in_features, self.w_group_size)
        record.update(weight_codes_packed=pack_codes(torch.cat(all_codes), self.w_bits),
                      weight_scales=torch.cat(all_scales), weight_zeros_packed=pack_codes(torch.cat(all_zeros), self.w_bits),
                      weight_shape=(self.out_features, self.in_features),
                      weight_group_shape=(self.out_features, self.in_features // size))
        return record

    @torch.no_grad()
    def lowrank_snapshot(self):
        return {name: getattr(self, name).detach().cpu().clone()
                for name in ("lowrank_U", "lowrank_V", "log_scale_delta")}

    @torch.no_grad()
    def lowrank_diagnostics(self, snapshot=None, base_record=None):
        """Actual active-arm clipping/code statistics, computed in row chunks."""
        if base_record is not None and (base_record["in_features"], base_record["out_features"]) != (self.in_features, self.out_features):
            raise ValueError("Base record shape mismatch")
        total = self.out_features * self.in_features
        reference_sq = delta_sq = scale_delta_sq = base_scale_sq = 0.0
        clipped = changed = scale_changed = zero_changed = 0
        occupancy = torch.zeros(1 << self.w_bits, dtype=torch.int64)
        ratio_min, ratio_max = math.inf, -math.inf
        for start in range(0, self.out_features, self.row_chunk):
            end = min(start + self.row_chunk, self.out_features)
            codes, scale, zero, low, high, values, reference = self._components(*self._row_args(start, end), ste=False)
            reference_sq += reference.square().sum().item()
            delta_sq += (values.reshape_as(reference) - reference).square().sum().item()
            clipped += ((values < low) | (values > high)).sum().item()
            flat = codes.to(device="cpu", dtype=torch.uint8).reshape(-1)
            occupancy += torch.bincount(flat.long(), minlength=1 << self.w_bits)
            if base_record is not None:
                offset, count = start * self.in_features, flat.numel()
                per_byte = 8 // self.w_bits
                packed = base_record["weight_codes_packed"][offset // per_byte:(offset + count + per_byte - 1) // per_byte].cpu()
                before = unpack_codes(packed, packed.numel() * per_byte, self.w_bits)[offset % per_byte:offset % per_byte + count]
                changed += (flat != before).sum().item()
            initial_scale = self.base_scale[start:end].float()
            scale_changed += (scale != initial_scale).sum().item()
            zero_changed += (zero != self.base_zero[start:end]).sum().item()
            scale_delta_sq += (scale - initial_scale).square().sum().item()
            base_scale_sq += initial_scale.square().sum().item()
            ratio = scale / initial_scale
            ratio_min, ratio_max = min(ratio_min, ratio.min().item()), max(ratio_max, ratio.max().item())
        groups = self.base_scale.numel()
        result = dict(rank=self.rank, alpha=self.alpha, arm=self.arm, joint=self.joint,
                      relative_delta_norm=math.sqrt(delta_sq / max(reference_sq, 1e-30)),
                      code_occupancy=(occupancy.double() / total).tolist(), clipped_fraction=clipped / total,
                      code_change_fraction=None if base_record is None else changed / total,
                      scale_change_fraction=scale_changed / groups,
                      zero_change_fraction=zero_changed / groups,
                      relative_scale_change_norm=math.sqrt(scale_delta_sq / max(base_scale_sq, 1e-30)),
                      scale_ratio_min=ratio_min, scale_ratio_max=ratio_max,
                      activation_clipping_frozen=not self.activation_clip_logits.requires_grad)
        for name in ("lowrank_U", "lowrank_V", "log_scale_delta"):
            p = getattr(self, name)
            result[name + "_norm"] = p.float().norm().item()
            result[name + "_grad_norm"] = None if p.grad is None else p.grad.float().norm().item()
            result[name + "_dtype"] = str(p.dtype)
            if snapshot is not None and name in snapshot:
                old, now = snapshot[name].float().cpu(), p.detach().float().cpu()
                result[name + "_change_norm"] = (now - old).norm().item()
                result[name + "_changed_fraction"] = (now != old).float().mean().item()
        return result

    diagnostics = lowrank_diagnostics


H1GroupedQuantLinear = GroupScaleLowRankQuantLinear
