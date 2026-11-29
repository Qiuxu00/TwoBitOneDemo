"""Packed single-scale W2 / BF16-carried A4 matrix multiplication candidates.

The caller supplies the result of the existing group-64 A4 quantize/dequantize
operation. This module never changes activation quantization. It reconstructs
each W2 weight in FP32 and rounds it to BF16 *before* multiplication, matching
the exported single-scale weight values. Larger inner-dimension tiles change
the accumulation order relative to torch.nn.functional.linear; output error
must be measured, and bitwise output equivalence is not promised.

No complete BF16 weight matrix is written by ``launch``. The separate decoder
is provided only for the existing matrix baseline and numerical comparisons.
These operators are inference-only and implement no backward function.
"""
from __future__ import annotations

from collections.abc import Mapping
import math

import torch
import triton
import triton.language as tl


DEFAULT_CONFIG = {"BM": 32, "BN": 64, "BK": 128, "num_warps": 4, "num_stages": 3}
GROUP_SIZE = 64


@triton.jit
def _packed_w2_matmul(
    X, Q, S, Z, BIAS, Y,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    columns = tl.program_id(1) * BN + tl.arange(0, BN)
    inner_lane = tl.arange(0, BK)
    byte_lane = tl.arange(0, BK // 4)
    group_lane = tl.arange(0, BK // 64)
    shifts = tl.arange(0, 4) * 2
    groups: tl.constexpr = K // 64
    accumulator = tl.zeros((BM, BN), dtype=tl.float32)

    # One iteration spans two or four complete quantization groups. In
    # particular, K=11008 has a masked final half-tile when BK=256.
    for block in range(tl.cdiv(K, BK)):
        start = block * BK
        inner = start + inner_lane
        activation = tl.load(
            X + rows[:, None] * K + inner[None, :],
            mask=(rows[:, None] < M) & (inner[None, :] < K), other=0,
        )

        # Read each packed byte once in contiguous row-major [BN, BK/4]
        # order, then reconstruct the contiguous logical [BN, BK] tile.
        byte_column = start // 4 + byte_lane
        packed = tl.load(
            Q + columns[:, None] * (K // 4) + byte_column[None, :],
            mask=(columns[:, None] < N) & (byte_column[None, :] < K // 4),
            other=0,
        ).to(tl.int32)
        codes = (packed[:, :, None] >> shifts[None, None, :]) & 3
        grouped_codes = tl.reshape(codes, (BN, BK // 64, 64))

        group_column = start // 64 + group_lane
        metadata_index = columns[:, None] * groups + group_column[None, :]
        metadata_mask = (columns[:, None] < N) & (group_column[None, :] < groups)
        scales = tl.load(S + metadata_index, mask=metadata_mask, other=0).to(tl.float32)
        zeros = tl.load(Z + metadata_index, mask=metadata_mask, other=0).to(tl.float32)
        grouped_weight = (grouped_codes.to(tl.float32) - zeros[:, :, None]) * scales[:, :, None]
        weight = tl.reshape(grouped_weight, (BN, BK)).to(tl.bfloat16)

        # Tensor-core operands are BF16, with FP32 accumulation. Scaling
        # after an integer inner product would be a different algorithm.
        accumulator = tl.dot(activation, tl.trans(weight), accumulator)

    if HAS_BIAS:
        bias = tl.load(BIAS + columns, mask=columns < N, other=0).to(tl.float32)
        accumulator = accumulator + bias[None, :]
    tl.store(
        Y + rows[:, None] * N + columns[None, :],
        accumulator.to(tl.bfloat16),
        mask=(rows[:, None] < M) & (columns[None, :] < N),
    )


@triton.jit
def _decode_single_w2(Q, S, Z, W, COUNT: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = index < COUNT
    packed = tl.load(Q + index // 4, mask=valid, other=0).to(tl.int32)
    code = (packed >> ((index % 4) * 2)) & 3
    scale = tl.load(S + index // 64, mask=valid, other=0).to(tl.float32)
    zero = tl.load(Z + index // 64, mask=valid, other=0).to(tl.float32)
    weight = (code.to(tl.float32) - zero) * scale
    tl.store(W + index, weight.to(tl.bfloat16), mask=valid)


def validate_config(config=None):
    """Return a complete launch configuration, without compiling or autotuning."""
    if config is not None and not isinstance(config, Mapping):
        raise TypeError("config must be a mapping with BM/BN/BK/num_warps/num_stages")
    values = dict(DEFAULT_CONFIG)
    if config is not None:
        unknown = set(config) - set(values)
        if unknown:
            raise ValueError(f"Unknown matrix configuration fields: {sorted(unknown)}")
        values.update(config)
    allowed = {"BM": (32, 64), "BN": (64, 128), "BK": (128, 256),
               "num_warps": (4, 8), "num_stages": (1, 2, 3, 4)}
    for key, permitted in allowed.items():
        value = values[key]
        if isinstance(value, bool) or not isinstance(value, int) or value not in permitted:
            raise ValueError(f"Unsupported {key}={value!r}; expected one of {permitted}")
    return values


def _validate_weight(module):
    if getattr(module, "kind", None) != "single":
        raise ValueError("This candidate supports only existing single-scale W2 exports")
    n, k = getattr(module, "out_features", None), getattr(module, "in_features", None)
    if (isinstance(n, bool) or isinstance(k, bool) or not isinstance(n, int)
            or not isinstance(k, int) or n <= 0 or k <= 0 or k % GROUP_SIZE):
        raise ValueError("Expected positive matrix dimensions with K divisible by 64")
    if getattr(module, "w_bits", 2) != 2 or getattr(module, "a_bits", 4) != 4:
        raise ValueError("Expected the W2A4 export format")
    tensors = {}
    for name, dtype in (("q2_packed", torch.uint8), ("scale", torch.bfloat16), ("z2", torch.int16)):
        tensor = getattr(module, name, None)
        if not isinstance(tensor, torch.Tensor) or tensor.dtype != dtype:
            raise TypeError(f"{name} must be a {dtype} tensor")
        if not tensor.is_cuda or not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous and CUDA-resident")
        tensors[name] = tensor
    device = tensors["q2_packed"].device
    if any(t.device != device for t in tensors.values()):
        raise ValueError("All packed weight tensors must be on the same CUDA device")
    if tensors["q2_packed"].numel() != n * k // 4:
        raise ValueError("Packed W2 byte count differs from N*K/4")
    if any(tuple(tensors[name].shape) != (n, k // GROUP_SIZE) for name in ("scale", "z2")):
        raise ValueError("Scale and zero-point shapes must both be [N, K/64]")
    bias = getattr(module, "bias", None)
    if bias is not None:
        if not isinstance(bias, torch.Tensor) or bias.dtype != torch.bfloat16:
            raise TypeError("The optional reference bias must be BF16")
        if tuple(bias.shape) != (n,) or not bias.is_contiguous() or bias.device != device:
            raise ValueError("Bias must be contiguous [N] on the weight device")
    return n, k, device, bias, tuple(tensors.values())


def _require_inference(tensors):
    if torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in tensors):
        raise RuntimeError("Packed W2 candidates are inference-only; no backward is implemented")


def validate_inputs(x, module):
    """Validate metadata only; no host/device copy or GPU synchronization occurs.

    The caller is responsible for supplying the existing A4 QDQ values; these
    metadata checks cannot establish that a generic BF16 tensor was quantized.
    Strided inputs are rejected rather than silently copying inside a timing.
    """
    n, k, device, bias, weights = _validate_weight(module)
    if not isinstance(x, torch.Tensor) or x.dtype != torch.bfloat16:
        raise TypeError("x must be the BF16 output of the existing A4 QDQ operation")
    if x.ndim < 1 or x.shape[-1] != k:
        raise ValueError("The input's final dimension must equal the exported weight K")
    if x.device != device or not x.is_contiguous():
        raise ValueError("x must be contiguous on the same CUDA device as the weights")
    _require_inference((x, *weights, bias))
    shape = tuple(x.shape)
    return shape, math.prod(shape[:-1]), n, k, bias


def launch(x, module, config=None):
    """Multiply prequantized BF16 activations by packed W2 without a dense weight.

    ``config`` accepts BM=32/64, BN=64/128, BK=128/256, num_warps=4/8,
    and num_stages=1..4. A large candidate may exceed the GPU's shared-memory
    or register limits; that compilation failure is exposed to the benchmark,
    never replaced silently by another algorithm or shape.
    """
    shape, m, n, k, bias = validate_inputs(x, module)
    values = validate_config(config)
    result = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    if m:
        with torch.cuda.device(x.device):
            _packed_w2_matmul[(triton.cdiv(m, values["BM"]), triton.cdiv(n, values["BN"]))](
                x, module.q2_packed, module.scale, module.z2,
                module.q2_packed if bias is None else bias, result,
                m, n, k, bias is not None,
                values["BM"], values["BN"], values["BK"],
                num_warps=values["num_warps"], num_stages=values["num_stages"],
                enable_fp_fusion=False,
            )
    return result.reshape(shape[:-1] + (n,))


def decode_weight_one_kernel(module, out=None):
    """Restore this one matrix to the existing BF16 values for comparison.

    The module and its optional dense-weight cache are left untouched. ``out``
    may provide a contiguous CUDA BF16 [N, K] workspace; every element is
    overwritten, and that exact tensor is returned without a new allocation.
    It must not share storage with the packed weights, scales, zeros, or bias.

    The caller controls lifetime and stream ordering. Reusing a workspace for
    decode -> F.linear -> decode is safe on the same CUDA stream. Separate
    streams require independent workspaces or explicit synchronization, and
    inference consumers must finish before their workspace is overwritten.
    """
    n, k, device, bias, weights = _validate_weight(module)
    _require_inference((*weights, bias))
    if out is None:
        output = torch.empty((n, k), dtype=torch.bfloat16, device=device)
    else:
        if not isinstance(out, torch.Tensor):
            raise TypeError("out must be a torch tensor")
        if out.dtype != torch.bfloat16 or tuple(out.shape) != (n, k) or out.device != device:
            raise ValueError("out must be BF16 [N, K] on the packed weight CUDA device")
        if not out.is_contiguous() or out.requires_grad or out.is_conj() or out.is_neg():
            raise ValueError("out must be contiguous, have no view flags, and not require gradients")
        output_start = out.data_ptr()
        output_end = output_start + out.numel() * out.element_size()
        output_storage = out.untyped_storage().data_ptr()
        for source in (*weights, bias):
            if source is None:
                continue
            source_start = source.data_ptr()
            source_end = source_start + source.numel() * source.element_size()
            if (source.untyped_storage().data_ptr() == output_storage or
                    (output_start < source_end and source_start < output_end)):
                raise ValueError("out must not alias packed weight, scale, zero-point, or bias storage")
        output = out
    with torch.cuda.device(device):
        _decode_single_w2[(triton.cdiv(n * k, 1024),)](
            module.q2_packed, module.scale, module.z2, output, n * k, 1024,
            num_warps=4, enable_fp_fusion=False,
        )
    return output
