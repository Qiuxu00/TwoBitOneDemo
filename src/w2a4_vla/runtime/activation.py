"""Inference-only group-64 A4 fusion with the existing quantizer's rounding.

The scale is rounded to BF16 before the zero point and codes are computed.
Tensor division and nearest-even rounding use explicit PTX instructions.
Launches disable FP fusion.  No full FP32 activation temporary is allocated.

Inputs must be nonempty, contiguous floating CUDA tensors with a last
dimension divisible by 64. Normal model inputs are finite, with finite FP32
group ranges. Training and autograd are deliberately unsupported.
"""
from __future__ import annotations

import math

import torch
import triton
import triton.language as tl


GROUP_SIZE = 64
SUPPORTED_GROUPS_PER_PROGRAM = (4, 8, 16)


@triton.jit
def _divide_rn(a, b):
    return tl.inline_asm_elementwise(
        "div.rn.f32 $0, $1, $2;", constraints="=f,f,f", args=[a, b],
        dtype=tl.float32, is_pure=True, pack=1,
    )


@triton.jit
def _nearest_even(value):
    return tl.inline_asm_elementwise(
        "cvt.rni.f32.f32 $0, $1;", constraints="=f,f", args=[value],
        dtype=tl.float32, is_pure=True, pack=1,
    )


@triton.jit
def _components(value):
    low = tl.minimum(tl.min(value, axis=1), 0.0)
    high = tl.maximum(tl.max(value, axis=1), 0.0)
    # The existing PyTorch CUDA scalar /15 uses an FP32 reciprocal multiply.
    scale = tl.maximum((high - low) * (1.0 / 15.0), 1.0e-8)
    scale = scale.to(tl.bfloat16).to(tl.float32)
    zero = tl.minimum(tl.maximum(_nearest_even(_divide_rn(-low, scale)), 0.0), 15.0)
    codes = _nearest_even(_divide_rn(value, scale[:, None])) + zero[:, None]
    codes = tl.minimum(tl.maximum(codes, 0.0), 15.0)
    return codes, scale, zero


@triton.jit
def _qdq_kernel(X, Y, GROUPS: tl.constexpr, GP: tl.constexpr):
    group = tl.program_id(0) * GP + tl.arange(0, GP)
    lane = tl.arange(0, 64)
    offset = group[:, None] * 64 + lane[None, :]
    value = tl.load(X + offset, mask=group[:, None] < GROUPS, other=0.0).to(tl.float32)
    codes, scale, zero = _components(value)
    dequantized = ((codes - zero[:, None]) * scale[:, None]).to(tl.bfloat16)
    tl.store(Y + offset, dequantized, mask=group[:, None] < GROUPS)


@triton.jit
def _pack_kernel(X, Q, S, Z, GROUPS: tl.constexpr, GP: tl.constexpr):
    group = tl.program_id(0) * GP + tl.arange(0, GP)
    lane = tl.arange(0, 64)
    offset = group[:, None] * 64 + lane[None, :]
    value = tl.load(X + offset, mask=group[:, None] < GROUPS, other=0.0).to(tl.float32)
    codes, scale, zero = _components(value)
    pairs = tl.reshape(codes.to(tl.int32), (GP, 32, 2))
    shifts = tl.arange(0, 2) * 4
    packed = tl.sum(pairs << shifts[None, None, :], axis=2).to(tl.uint8)
    pair = tl.arange(0, 32)
    tl.store(Q + group[:, None] * 32 + pair[None, :], packed,
             mask=group[:, None] < GROUPS)
    tl.store(S + group, scale.to(tl.bfloat16), mask=group < GROUPS)
    tl.store(Z + group, zero.to(tl.uint8), mask=group < GROUPS)


def _shape(x):
    if not isinstance(x, torch.Tensor) or x.ndim < 1 or not x.numel():
        raise ValueError("Expected a nonempty tensor with at least one dimension")
    if not x.is_floating_point():
        raise TypeError("A4 inputs must be floating point")
    shape = tuple(x.shape)
    if shape[-1] % GROUP_SIZE:
        raise ValueError("The A4 last dimension must be divisible by 64")
    return shape, math.prod(shape[:-1]), shape[-1]


def _input(x, groups_per_program, num_warps):
    shape, rows, width = _shape(x)
    if not x.is_cuda or not x.is_contiguous():
        raise ValueError("Fused A4 requires contiguous CUDA input; no implicit copy is made")
    if x.dtype not in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
        raise TypeError("Unsupported A4 input dtype")
    if torch.is_grad_enabled() and x.requires_grad:
        raise RuntimeError("Fused A4 is inference-only; use the training quantizer for gradients")
    if groups_per_program not in SUPPORTED_GROUPS_PER_PROGRAM:
        raise ValueError("groups_per_program must be 4, 8, or 16")
    if num_warps not in (1, 2, 4, 8):
        raise ValueError("num_warps must be 1, 2, 4, or 8")
    return shape, rows, width, x.numel() // GROUP_SIZE


def _output(out, shape, dtype, x):
    if not isinstance(out, torch.Tensor):
        raise TypeError("Preallocated output must be a torch tensor")
    if tuple(out.shape) != tuple(shape) or out.dtype != dtype or out.device != x.device:
        raise ValueError("Preallocated output has the wrong shape, dtype, or device")
    if not out.is_contiguous() or out.requires_grad:
        raise ValueError("Preallocated output must be contiguous and must not require gradients")
    # Reject even partially overlapping views: different groups can run in
    # parallel, so displaced input/output aliases would create data races.
    if out.untyped_storage().data_ptr() == x.untyped_storage().data_ptr():
        raise ValueError("Input and output must not share storage")


def fused_qdq(x, out=None, *, groups_per_program=8, num_warps=4):
    """Quantize and dequantize A4 to BF16 in one CUDA kernel launch.

    ``out`` optionally supplies a contiguous BF16 tensor with the original
    input shape. Tail groups are masked; no padding or temporary copy is made.
    """
    shape, _, _, groups = _input(x, groups_per_program, num_warps)
    if out is None:
        out = torch.empty(shape, dtype=torch.bfloat16, device=x.device)
    else:
        _output(out, shape, torch.bfloat16, x)
    _qdq_kernel[(triton.cdiv(groups, groups_per_program),)](
        x, out, groups, groups_per_program, num_warps=num_warps,
        enable_fp_fusion=False,
    )
    return out


def fused_pack(x, out=None, *, groups_per_program=8, num_warps=4):
    """Return (packed UINT8 codes, BF16 scales, UINT8 zeros, input shape).

    Arrays have flattened leading dimensions: [rows,K/2], [rows,K/64],
    [rows,K/64]. Low nibble first. ``out`` may supply these three arrays.
    """
    shape, rows, width, groups = _input(x, groups_per_program, num_warps)
    shapes = ((rows, width // 2), (rows, width // GROUP_SIZE), (rows, width // GROUP_SIZE))
    dtypes = (torch.uint8, torch.bfloat16, torch.uint8)
    if out is None:
        packed, scale, zero = (torch.empty(s, dtype=d, device=x.device) for s, d in zip(shapes, dtypes))
    else:
        if not isinstance(out, (tuple, list)) or len(out) != 3:
            raise ValueError("Packed output must contain exactly three preallocated tensors")
        for value, wanted_shape, dtype in zip(out, shapes, dtypes):
            _output(value, wanted_shape, dtype, x)
        if len({value.untyped_storage().data_ptr() for value in out}) != 3:
            raise ValueError("Packed output arrays must not share storage")
        packed, scale, zero = out
    _pack_kernel[(triton.cdiv(groups, groups_per_program),)](
        x, packed, scale, zero, groups, groups_per_program, num_warps=num_warps,
        enable_fp_fusion=False,
    )
    return packed, scale, zero, shape


def _reference_components(x):
    shape, rows, width = _shape(x)
    value = x.float().reshape(*shape[:-1], width // GROUP_SIZE, GROUP_SIZE)
    low = value.amin(-1, keepdim=True).clamp(max=0)
    high = value.amax(-1, keepdim=True).clamp(min=0)
    scale = ((high - low) / 15).clamp_min(1e-8).bfloat16().float()
    zero = (-low / scale).round().clamp(0, 15)
    quotient = value / scale
    rounded = quotient.round().detach() + (quotient - quotient.detach())
    codes = (rounded + zero).clamp(0, 15)
    return codes, scale, zero, shape, rows, width


def reference_activation(x):
    """Unchanged PyTorch quantize/dequantize formula for value comparisons."""
    codes, scale, zero, shape, _, _ = _reference_components(x)
    return (scale * (codes - zero)).reshape(shape).bfloat16()


@torch.no_grad()
def reference_pack(x):
    """PyTorch A4 code/scale/zero reference, also usable on CPU."""
    codes, scale, zero, shape, rows, width = _reference_components(x)
    pairs = codes.to(torch.uint8).reshape(rows, width // 2, 2)
    packed = pairs[..., 0] | (pairs[..., 1] << 4)
    return (packed.contiguous(), scale.reshape(rows, width // GROUP_SIZE).bfloat16(),
            zero.reshape(rows, width // GROUP_SIZE).to(torch.uint8), shape)
