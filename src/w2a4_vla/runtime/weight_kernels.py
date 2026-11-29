"""Inference-only group-64 W2 decoding and tiled BF16 matrix multiplication.

The packed codes, BF16 scales, and INT16 zero points are never modified.
BF16 reconstruction occurs before every multiply, matching the existing
ExportedLinear weight values. Matrix multiplication may differ in accumulation
order from torch.nn.functional.linear and requires output comparison.
Both single-scale and nested W2-to-W4 representations are supported. Nested
decoding preserves the intermediate round/clamp and never creates a full Q4
tensor or lookup table.
"""
from __future__ import annotations

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _nearest_even(value):
    return tl.inline_asm_elementwise(
        "cvt.rni.f32.f32 $0, $1;", constraints="=f,f", args=[value],
        dtype=tl.float32, is_pure=True, pack=1,
    )


@triton.jit
def _decode_kernel(
    P, S, Z, S4, Z4P, W,
    COUNT: tl.constexpr, NESTED: tl.constexpr, BLOCK: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = index < COUNT
    packed = tl.load(P + index // 4, mask=valid, other=0).to(tl.int32)
    code = (packed >> ((index % 4) * 2)) & 3
    group = index // 64
    scale = tl.load(S + group, mask=valid, other=0).to(tl.float32)
    zero = tl.load(Z + group, mask=valid, other=0).to(tl.float32)
    value = (code.to(tl.float32) - zero) * scale
    if NESTED:
        z4_byte = tl.load(Z4P + group // 2, mask=valid, other=0).to(tl.int32)
        zero4 = ((z4_byte >> ((group % 2) * 4)) & 15).to(tl.float32)
        scale4 = tl.load(S4 + group, mask=valid, other=0).to(tl.float32)
        code4 = tl.minimum(tl.maximum(_nearest_even(value) + zero4, 0.0), 15.0)
        value = (code4 - zero4) * scale4
    tl.store(W + index, value.to(tl.bfloat16), mask=valid)


@triton.jit
def _linear_kernel(
    X, AS, AZ, P, WS, WZ, S4, Z4P, BIAS, Y,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    PACKED_A: tl.constexpr, NESTED: tl.constexpr, HAS_BIAS: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    columns = tl.program_id(1) * BN + tl.arange(0, BN)
    lane = tl.arange(0, BK)
    groups: tl.constexpr = K // 64
    accumulator = tl.zeros((BM, BN), dtype=tl.float32)

    # BK is exactly one quantization group, so each row/column scale is
    # loaded once per group and broadcasts across its 64 input channels.
    for group in range(groups):
        inner = group * BK + lane
        packed_w = tl.load(
            P + columns[None, :] * (K // 4) + inner[:, None] // 4,
            mask=columns[None, :] < N, other=0,
        ).to(tl.int32)
        code_w = (packed_w >> ((inner[:, None] % 4) * 2)) & 3
        weight_group = columns * groups + group
        scale_w = tl.load(
            WS + weight_group, mask=columns < N, other=0,
        ).to(tl.float32)
        zero_w = tl.load(
            WZ + weight_group, mask=columns < N, other=0,
        ).to(tl.float32)
        weight_value = ((code_w.to(tl.float32) - zero_w[None, :])
                        * scale_w[None, :])
        if NESTED:
            z4_byte = tl.load(
                Z4P + weight_group // 2, mask=columns < N, other=0,
            ).to(tl.int32)
            zero4 = ((z4_byte >> ((weight_group % 2) * 4)) & 15).to(tl.float32)
            scale4 = tl.load(
                S4 + weight_group, mask=columns < N, other=0,
            ).to(tl.float32)
            code4 = tl.minimum(
                tl.maximum(_nearest_even(weight_value) + zero4[None, :], 0.0), 15.0,
            )
            weight_value = (code4 - zero4[None, :]) * scale4[None, :]
        weight = weight_value.to(tl.bfloat16)

        if PACKED_A:
            packed_a = tl.load(
                X + rows[:, None] * (K // 2) + inner[None, :] // 2,
                mask=rows[:, None] < M, other=0,
            ).to(tl.int32)
            code_a = (packed_a >> ((inner[None, :] % 2) * 4)) & 15
            scale_a = tl.load(
                AS + rows * groups + group, mask=rows < M, other=0,
            ).to(tl.float32)
            zero_a = tl.load(
                AZ + rows * groups + group, mask=rows < M, other=0,
            ).to(tl.float32)
            activation = ((code_a.to(tl.float32) - zero_a[:, None])
                          * scale_a[:, None]).to(tl.bfloat16)
        else:
            activation = tl.load(
                X + rows[:, None] * K + inner[None, :],
                mask=rows[:, None] < M, other=0,
            ).to(tl.bfloat16)

        accumulator = tl.dot(activation, weight, accumulator)

    if HAS_BIAS:
        bias = tl.load(BIAS + columns, mask=columns < N, other=0)
        accumulator += bias[None, :].to(tl.float32)
    tl.store(
        Y + rows[:, None] * N + columns[None, :],
        accumulator.to(tl.bfloat16),
        mask=(rows[:, None] < M) & (columns[None, :] < N),
    )


def _require_inference(*tensors):
    if torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in tensors):
        raise RuntimeError("W2 fusion kernels are inference-only and do not implement backward")


def _weight_metadata(module):
    if module.kind not in ("single", "nested"):
        raise ValueError("W2 fusion kernels require single or nested exported weights")
    nested = module.kind == "nested"
    # Single-scale launches use unused placeholder pointers; their loads are
    # eliminated by the compile-time NESTED branch.
    return (nested, module.s4 if nested else module.scale,
            module.z4_packed if nested else module.q2_packed)


def decode_weight(module):
    """Decode just this matrix in one kernel; caller controls its lifetime."""
    nested, scale4, zero4_packed = _weight_metadata(module)
    _require_inference(module.scale, scale4)
    out = torch.empty(
        (module.out_features, module.in_features),
        dtype=torch.bfloat16, device=module.q2_packed.device,
    )
    count = out.numel()
    _decode_kernel[(triton.cdiv(count, 1024),)](
        module.q2_packed, module.scale, module.z2, scale4, zero4_packed, out,
        count, nested, 1024,
        num_warps=4, enable_fp_fusion=False,
    )
    return out


def _linear(x, a_scale, a_zero, shape, module, packed_a):
    nested, scale4, zero4_packed = _weight_metadata(module)
    _require_inference(x, a_scale, a_zero, module.scale, scale4, module.bias)
    shape = tuple(shape)
    k, n = module.in_features, module.out_features
    if shape[-1] != k or k % 64:
        raise ValueError("Input must match the model's group-64 dimension")
    m = math.prod(shape[:-1])
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    if not m:
        return out.reshape(shape[:-1] + (n,))
    bias = module.bias
    _linear_kernel[(triton.cdiv(m, 32), triton.cdiv(n, 64))](
        x, a_scale, a_zero, module.q2_packed, module.scale, module.z2, scale4, zero4_packed,
        module.q2_packed if bias is None else bias, out,
        m, n, k, packed_a, nested, bias is not None, 32, 64, 64,
        num_warps=4, num_stages=3, enable_fp_fusion=False,
    )
    return out.reshape(shape[:-1] + (n,))


def linear_bf16(x_quantized, module):
    """Inference only: existing BF16-carried A4 and tiled single/nested W2."""
    x = x_quantized.contiguous()
    # Unused activation metadata pointers are compile-time eliminated.
    return _linear(x, x, x, x.shape, module, False)


def linear_packed(q4_packed, a_scale, a_zero, shape, module):
    """Inference only: packed A4/W2, reconstructed to BF16 only in a tile.

    `shape` is the original input shape, including its final K dimension.
    All input tensors must be contiguous: A4 stores low nibble first, and its
    scale/zero arrays have flattened shape [prod(shape[:-1]), K // 64].
    """
    return _linear(q4_packed, a_scale, a_zero, shape, module, True)
