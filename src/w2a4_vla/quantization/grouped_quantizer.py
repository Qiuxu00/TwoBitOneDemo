"""Isolated inherited-W2 quantizer with explicit A2/A4 execution.

Rows are output channels.  With row-vector inputs the paired transforms are
``x_t = x H`` and ``W_t = W H``, where normalized H is symmetric orthogonal.
The original W is a frozen BF16 buffer; only clipping logits are parameters.
All stored group scales are BF16 *during training as well as export*.
This module emulates low-bit multiplication with BF16 F.linear; it is not an
INT2 kernel.  The exported class holds packed weights and may decode one block
at a time under explicit caller control.
"""
from __future__ import annotations

import math
from typing import Any, Iterable

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


FORMAT = "teacher_ls_grouped_affine_v1"
MIN_SCALE = 1e-8


def round_ste(x: torch.Tensor) -> torch.Tensor:
    """Nearest-even hard forward, identity surrogate derivative."""
    return torch.round(x).detach() + (x - x.detach())


def fixed_hadamard(x: torch.Tensor, size: int = 64) -> torch.Tensor:
    """Right multiply disjoint final-axis blocks by normalized Sylvester H.

    Uses butterflies, no dense matrix or input-dependent learned transform.
    FP32 arithmetic is intentional and shared by training and exported paths.
    """
    xf = x.float()
    if size == 0:
        return xf
    if size < 1 or size & (size - 1) or xf.shape[-1] % size:
        raise ValueError("Hadamard size must be a power of two dividing input width")
    shape = xf.shape
    value = xf.reshape(*shape[:-1], shape[-1] // size, size)
    width = 1
    while width < size:
        pairs = value.reshape(*value.shape[:-1], size // (2 * width), 2, width)
        left, right = pairs[..., 0, :], pairs[..., 1, :]
        value = torch.stack((left + right, left - right), dim=-2).reshape_as(value)
        width *= 2
    return (value / math.sqrt(size)).reshape(shape)


def _group_size(width: int, group_size: int) -> int:
    actual = width if group_size == 0 else int(group_size)
    if actual < 1 or width % actual:
        raise ValueError(f"group size {group_size} does not divide width {width}")
    return actual


def _affine_quantize(grouped: torch.Tensor, logits: torch.Tensor,
                     ste: bool = True, bits: int = 2) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize final axis. logits broadcasts to (*group-prefix, 2).

    The group range includes zero.  The only learned values are the two
    clipping fractions.  Zero point is a derived integer, not a parameter.
    Returned codes/zero have floating dtype, allowing STE in training.
    """
    if bits not in (2, 4):
        raise ValueError("Affine grid must be 2 or 4 bits")
    maximum = (1 << bits) - 1
    values = grouped.float()
    ratios = logits.float().sigmoid()
    low = values.amin(dim=-1, keepdim=True).clamp(max=0) * ratios[..., 0:1]
    high = values.amax(dim=-1, keepdim=True).clamp(min=0) * ratios[..., 1:2]
    clipped = values.clamp(min=low, max=high)
    scale = ((high - low) / maximum).clamp_min(MIN_SCALE).to(torch.bfloat16).float()
    rounding = round_ste if ste else torch.round
    zero = rounding(-low / scale).clamp(0, maximum)
    codes = (rounding(clipped / scale) + zero).clamp(0, maximum)
    return codes, scale, zero


def quantize_activation(x: torch.Tensor, bits: int, group_size: int,
                        clip_logits: torch.Tensor) -> torch.Tensor:
    if bits == 16:
        return x.to(torch.bfloat16)
    if bits not in (2, 4):
        raise ValueError("Activation bits must be 2, 4 or 16")
    size = _group_size(x.shape[-1], group_size)
    grouped = x.float().reshape(*x.shape[:-1], x.shape[-1] // size, size)
    codes, scale, zero = _affine_quantize(grouped, clip_logits, bits=bits)
    return ((codes - zero) * scale).reshape_as(x).to(torch.bfloat16)


def pack_2bit(codes: torch.Tensor) -> torch.Tensor:
    """Four consecutive flattened unsigned codes per byte, low bits first."""
    if codes.numel():
        if not bool(((codes >= 0) & (codes <= 3)).all()):
            raise ValueError("2-bit packing requires codes in [0, 3]")
        if codes.is_floating_point() and not bool((codes == codes.round()).all()):
            raise ValueError("2-bit packing requires integer-valued codes")
    flat = codes.detach().reshape(-1).to(torch.uint8)
    padding = (-flat.numel()) % 4
    if padding:
        flat = F.pad(flat, (0, padding))
    lanes = flat.reshape(-1, 4)
    return lanes[:, 0] | (lanes[:, 1] << 2) | (lanes[:, 2] << 4) | (lanes[:, 3] << 6)


def unpack_2bit(packed: torch.Tensor, count: int) -> torch.Tensor:
    if packed.dtype != torch.uint8 or packed.ndim != 1 or packed.numel() != (count + 3) // 4:
        raise ValueError("invalid packed tensor dtype, shape, or length")
    lanes = torch.stack(tuple((packed >> shift) & 3 for shift in (0, 2, 4, 6)), dim=-1)
    return lanes.reshape(-1)[:count]


def pack_codes(codes: torch.Tensor, bits: int) -> torch.Tensor:
    if bits == 2:
        return pack_2bit(codes)
    if bits != 4:
        raise ValueError("Expected W2 or W4")
    if codes.numel() and not bool(((codes >= 0) & (codes <= 15) & (codes == codes.round())).all()):
        raise ValueError("W4 packing requires integer codes in [0,15]")
    flat = codes.detach().reshape(-1).to(torch.uint8)
    if flat.numel() % 2:
        flat = F.pad(flat, (0, 1))
    return flat[::2] | (flat[1::2] << 4)


def unpack_codes(packed: torch.Tensor, count: int, bits: int) -> torch.Tensor:
    if bits == 2:
        return unpack_2bit(packed, count)
    if bits != 4 or packed.dtype != torch.uint8 or packed.ndim != 1 or packed.numel() != (count + 1) // 2:
        raise ValueError("Invalid W4 packed tensor")
    return torch.stack((packed & 15, packed >> 4), dim=-1).reshape(-1)[:count]


class GroupedQuantLinear(nn.Module):
    """A trainable quantizer around frozen original linear weights."""

    def __init__(self, linear: nn.Linear, *, w_bits: int = 2, a_bits: int = 2,
                 w_group_size: int = 64, a_group_size: int = 64,
                 hadamard_size: int = 0, clip_init: float = .99,
                 row_chunk: int = 128, checkpoint_quantization: bool = True):
        super().__init__()
        if w_bits not in (2, 4, 16) or a_bits not in (2, 4, 16):
            raise ValueError("W and A must be 2/4/16 bits")
        if not 0 < clip_init < 1:
            raise ValueError("clip_init must be strictly between 0 and 1")
        if row_chunk <= 0:
            raise ValueError("row_chunk must be positive")
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.w_bits, self.a_bits = w_bits, a_bits
        self.w_group_size, self.a_group_size = int(w_group_size), int(a_group_size)
        _group_size(self.in_features, w_group_size)
        _group_size(self.in_features, a_group_size)
        if hadamard_size not in (0, 64) or (hadamard_size and self.in_features % hadamard_size):
            raise ValueError("this experiment allows no rotation or fixed H64 only")
        self.hadamard_size = hadamard_size
        self.row_chunk = int(row_chunk)
        self.checkpoint_quantization = bool(checkpoint_quantization)
        self.register_buffer("weight_reference", linear.weight.detach().to(torch.bfloat16).clone())
        self.register_buffer("bias", None if linear.bias is None else linear.bias.detach().to(torch.bfloat16).clone())
        logit = math.log(clip_init / (1 - clip_init))
        self.weight_clip_logits = nn.Parameter(torch.full(
            (self.out_features, 2), logit, device=linear.weight.device, dtype=torch.float32), requires_grad=w_bits in (2, 4))
        self.activation_clip_logits = nn.Parameter(torch.full(
            (2,), logit, device=linear.weight.device, dtype=torch.float32), requires_grad=a_bits in (2, 4))

    @classmethod
    def from_linear(cls, linear: nn.Linear, **kwargs: Any) -> "GroupedQuantLinear":
        return cls(linear, **kwargs)

    def quantizer_parameters(self) -> Iterable[nn.Parameter]:
        return (parameter for parameter in self.parameters() if parameter.requires_grad)

    def _quantize_weight_rows(self, reference: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        transformed = fixed_hadamard(reference, self.hadamard_size)
        if self.w_bits == 16:
            return transformed.to(torch.bfloat16)
        size = _group_size(self.in_features, self.w_group_size)
        grouped = transformed.reshape(transformed.shape[0], self.in_features // size, size)
        codes, scale, zero = _affine_quantize(grouped, logits[:, None, :], bits=self.w_bits)
        return ((codes - zero) * scale).reshape_as(transformed).to(torch.bfloat16)

    def quantized_weight(self) -> torch.Tensor:
        chunks = []
        for start in range(0, self.out_features, self.row_chunk):
            rows = self.weight_reference[start:start + self.row_chunk]
            logits = self.weight_clip_logits[start:start + self.row_chunk]
            if self.checkpoint_quantization and torch.is_grad_enabled() and logits.requires_grad:
                chunks.append(checkpoint(self._quantize_weight_rows, rows, logits, use_reentrant=False))
            else:
                chunks.append(self._quantize_weight_rows(rows, logits))
        return torch.cat(chunks, dim=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        transformed = fixed_hadamard(x, self.hadamard_size)
        activation = quantize_activation(transformed, self.a_bits, self.a_group_size, self.activation_clip_logits)
        return F.linear(activation, self.quantized_weight(), self.bias)

    @torch.no_grad()
    def export_record(self) -> dict[str, Any]:
        record: dict[str, Any] = {
            "format": FORMAT,
            "in_features": self.in_features, "out_features": self.out_features,
            "w_bits": self.w_bits, "a_bits": self.a_bits,
            "w_group_size": self.w_group_size, "a_group_size": self.a_group_size,
            "hadamard_size": self.hadamard_size,
            "transform": "xH_WH_normalized_sylvester" if self.hadamard_size else "identity",
            "rounding": "nearest_even", "scale_dtype": "bfloat16", "compute_dtype": "bfloat16",
            "zero_point_dtype": f"uint{self.w_bits}", "packing": f"{8 // self.w_bits}_unsigned_codes_per_uint8_lsb_first" if self.w_bits < 16 else "unpacked_bfloat16",
            "min_scale_before_bf16": MIN_SCALE,
            "activation_clip_logits": self.activation_clip_logits.detach().float().cpu().clone(),
            "bias": None if self.bias is None else self.bias.detach().cpu().clone(),
        }
        if self.w_bits == 16:
            record["weight_bf16"] = self.quantized_weight().cpu()
            return record
        size = _group_size(self.in_features, self.w_group_size)
        all_codes, all_scales, all_zeros = [], [], []
        for start in range(0, self.out_features, self.row_chunk):
            transformed = fixed_hadamard(self.weight_reference[start:start + self.row_chunk], self.hadamard_size)
            grouped = transformed.reshape(transformed.shape[0], self.in_features // size, size)
            codes, scale, zero = _affine_quantize(grouped, self.weight_clip_logits[start:start + self.row_chunk, None, :], ste=False, bits=self.w_bits)
            all_codes.append(codes.to(torch.uint8).cpu())
            all_scales.append(scale.squeeze(-1).to(torch.bfloat16).cpu())
            all_zeros.append(zero.squeeze(-1).to(torch.uint8).cpu())
        record.update({
            "weight_codes_packed": pack_codes(torch.cat(all_codes), self.w_bits),
            "weight_scales": torch.cat(all_scales),
            "weight_zeros_packed": pack_codes(torch.cat(all_zeros), self.w_bits),
            "weight_shape": (self.out_features, self.in_features),
            "weight_group_shape": (self.out_features, self.in_features // size),
        })
        return record


class ExportedGroupedQuantLinear(nn.Module):
    """Independent packed-weight execution; optionally cache decoded BF16 W.

    Caller should enable materialization for only the currently executing
    block when measuring bounded-memory execution.  No original W is stored.
    """

    def __init__(self, record: dict[str, Any], *, device: torch.device | str | None = None,
                 cache_decoded_weight: bool = False):
        super().__init__()
        if record.get("format") != FORMAT:
            raise ValueError("not a candidate-1 export")
        if record.get("scale_dtype") != "bfloat16" or record.get("rounding") != "nearest_even":
            raise ValueError("unsupported export numerical semantics")
        for name in ("in_features", "out_features", "w_bits", "a_bits", "w_group_size", "a_group_size", "hadamard_size"):
            setattr(self, name, int(record[name]))
        if self.a_bits not in (2, 4, 16):
            raise ValueError("Unsupported exported activation bits")
        _group_size(self.in_features, self.w_group_size)
        _group_size(self.in_features, self.a_group_size)
        self.cache_decoded_weight = bool(cache_decoded_weight)
        self.register_buffer("activation_clip_logits", record["activation_clip_logits"].detach().to(device=device, dtype=torch.float32).clone())
        self.register_buffer("bias", None if record["bias"] is None else record["bias"].detach().to(device=device, dtype=torch.bfloat16).clone())
        self.register_buffer("_decoded_weight", None, persistent=False)
        if self.w_bits == 16:
            self.register_buffer("weight_bf16", record["weight_bf16"].detach().to(device=device, dtype=torch.bfloat16).clone())
        elif self.w_bits in (2, 4):
            self.register_buffer("weight_codes_packed", record["weight_codes_packed"].detach().to(device=device, dtype=torch.uint8).clone())
            self.register_buffer("weight_scales", record["weight_scales"].detach().to(device=device, dtype=torch.bfloat16).clone())
            self.register_buffer("weight_zeros_packed", record["weight_zeros_packed"].detach().to(device=device, dtype=torch.uint8).clone())
        else:
            raise ValueError("unsupported exported weight bits")

    @classmethod
    def from_record(cls, record: dict[str, Any], **kwargs: Any) -> "ExportedGroupedQuantLinear":
        return cls(record, **kwargs)

    def decode_weight(self) -> torch.Tensor:
        if self.w_bits == 16:
            return self.weight_bf16
        size = _group_size(self.in_features, self.w_group_size)
        groups = self.in_features // size
        codes = unpack_codes(self.weight_codes_packed, self.out_features * self.in_features, self.w_bits).reshape(self.out_features, groups, size).float()
        zero = unpack_codes(self.weight_zeros_packed, self.out_features * groups, self.w_bits).reshape(self.out_features, groups, 1).float()
        scale = self.weight_scales.float().reshape(self.out_features, groups, 1)
        return ((codes - zero) * scale).reshape(self.out_features, self.in_features).to(torch.bfloat16)

    def materialize_weight(self) -> torch.Tensor:
        if self._decoded_weight is None:
            self._decoded_weight = self.decode_weight()
        return self._decoded_weight

    def release_weight(self) -> None:
        self._decoded_weight = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        transformed = fixed_hadamard(x, self.hadamard_size)
        activation = quantize_activation(transformed, self.a_bits, self.a_group_size, self.activation_clip_logits)
        weight = self._decoded_weight
        if weight is None:
            weight = self.materialize_weight() if self.cache_decoded_weight else self.decode_weight()
        return F.linear(activation, weight, self.bias)
