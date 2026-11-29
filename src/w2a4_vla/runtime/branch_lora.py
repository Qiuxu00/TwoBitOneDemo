"""Independent BF16 LoRA branches for OFT latency measurement only.

Install after optimize.install() and close before that controller is closed.
Every one of the 224 projections executes, without folding or quantization:

    base_W2A4(x) + (alpha / rank) * linear(linear(x, V), U)

The branch receives the original BF16 projection input, before the base A4
quantizer. Historical training instead quantized W_reference + alpha/r * UV;
attaching its U/V here is NOT a claim of numerical or accuracy equivalence.
Theta is a learned quantizer scale correction, not a separate LoRA branch,
and is deliberately not loaded or applied by this module.

Without adapter_path/adapters, use deterministic nonzero random U/V. This
default is clearly labeled synthetic timing only; it is not trained LoRA.
The controller owns the frozen tensors outside model parameters/buffers, so
add stats()['params_bytes'] when reporting total resident model storage.
"""
from __future__ import annotations

import gzip
import math
from pathlib import Path
import re
import types
from collections.abc import Mapping

import torch
from torch.nn import functional as F


PROJECTIONS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
               "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
_OWNER = "_oft_independent_lora_controller"
_KEY = re.compile(r"(?:^|\.)(\d+)\.(self_attn\.(?:q_proj|k_proj|v_proj|o_proj)"
                  r"|mlp\.(?:gate_proj|up_proj|down_proj))$")


def _canonical_key(key):
    if isinstance(key, tuple) and len(key) == 2:
        key = f"{key[0]}.{key[1]}"
    match = _KEY.search(str(key))
    if not match:
        raise ValueError(f"Unrecognized LoRA projection key: {key}")
    return f"{int(match[1])}.{match[2]}"


def adapter_map_from_training(state, *, block_index=None):
    """Normalize selected training tensors or explicit {projection: {U,V}}.

    Supports global keys such as 0.self_attn.q_proj.lowrank_U, model-prefixed
    global keys, and block-local keys when block_index is explicitly given.
    A checkpoint's selected state is required when that field is present;
    there is no silent fallback to the last training state.
    """
    if not isinstance(state, Mapping):
        raise TypeError("LoRA state must be a mapping")
    if "selected" in state:
        state = state["selected"]
        if not isinstance(state, Mapping):
            raise ValueError("Checkpoint has no selected LoRA state")
    result = {}

    def put(name, factor, tensor):
        if block_index is not None:
            name = f"{int(block_index)}.{name}"
        key = _canonical_key(name)
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{key}.{factor} is not a tensor")
        entry = result.setdefault(key, {})
        if factor in entry:
            raise ValueError(f"Duplicate factor {key}.{factor}")
        entry[factor] = tensor

    for name, value in state.items():
        if isinstance(value, Mapping) and ("U" in value or "lowrank_U" in value):
            for factor in ("U", "V"):
                field = factor if factor in value else f"lowrank_{factor}"
                if field not in value:
                    raise ValueError(f"Missing {name}.{factor}")
                put(name, factor, value[field])
        elif isinstance(name, str) and name.endswith((".lowrank_U", ".lowrank_V")):
            projection, factor = name.rsplit(".lowrank_", 1)
            put(projection, factor, value)
        # Historical theta tensors and optimizer metadata do not describe
        # an independent BF16 residual branch; they are intentionally ignored.
    if not result:
        raise ValueError("No LoRA U/V pairs found in state")
    for key, factors in result.items():
        if set(factors) != {"U", "V"}:
            raise ValueError(f"Incomplete LoRA U/V pair: {key}")
    return result


def _load_training_file(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as stream:
        # No unrestricted-pickle fallback: the historical state consists of
        # tensors, builtin mappings, scalars, and optimizer state only.
        return torch.load(stream, map_location="cpu", weights_only=True)


def load_adapters(path):
    """Load one global checkpoint or all 32 block training checkpoints."""
    path = Path(path)
    if path.is_file():
        state = _load_training_file(path)
        metadata = {key: state.get(key) for key in
                    ("format", "base", "branch", "selected_epoch")}
        return adapter_map_from_training(state), dict(
            path=str(path), layout="selected_global_or_explicit", checkpoint=metadata)
    if not path.is_dir():
        raise FileNotFoundError(path)
    blocks = path / "blocks" if (path / "blocks").is_dir() else path
    result, sources = {}, []
    for index in range(32):
        candidate = blocks / f"{index:02d}" / "training.pt.gz"
        if not candidate.is_file():
            candidate = candidate.with_suffix("")
        if not candidate.is_file():
            raise FileNotFoundError(f"Missing block {index} training.pt(.gz) in {blocks}")
        state = _load_training_file(candidate)
        if state.get("rank", 32) != 32 or state.get("alpha", 16.) != 16.:
            raise ValueError(f"Historical rank/alpha does not match rank32/alpha16: {candidate}")
        result.update(adapter_map_from_training(state, block_index=index))
        sources.append(dict(block=index, path=str(candidate), base=state.get("base"),
                            selected_epoch=state.get("selected_epoch")))
    return result, dict(path=str(path), layout="32_selected_block_states", checkpoints=sources)


def _same_method(left, right):
    return (left is right or
            (getattr(left, "__self__", None) is getattr(right, "__self__", None)
             and getattr(left, "__func__", None) is not None
             and getattr(left, "__func__", None) is getattr(right, "__func__", None)))


class Controller:
    def __init__(self, model, *, rank=32, alpha=16., adapter_path=None,
                 adapters=None, seed=7, synthetic_u_std=0.001, count_calls=False):
        if type(rank) is not int or rank != 32 or float(alpha) != 16.:
            raise ValueError("This comparison requires rank=32 and alpha=16")
        if not math.isfinite(synthetic_u_std) or synthetic_u_std <= 0:
            raise ValueError("synthetic_u_std must be positive and finite")
        if adapter_path is not None and adapters is not None:
            raise ValueError("Use adapter_path or adapters, not both")
        if getattr(model, _OWNER, None) is not None:
            raise RuntimeError("Independent LoRA is already installed")
        if model.training:
            raise ValueError("Use an eval-mode model for latency measurement")
        layers = model.language_model.model.layers
        if len(layers) != 32:
            raise ValueError("Expected the 32-block OFT language model")
        self.model, self.rank, self.alpha = model, rank, float(alpha)
        self.seed, self.synthetic_u_std = int(seed), float(synthetic_u_std)
        self.synthetic = adapters is None and adapter_path is None
        self.closed, self.originals, self.factors = False, [], {}
        self.count_calls, self.forward_calls = bool(count_calls), 0
        self._configured_params_count = 0
        self._configured_params_bytes = 0
        self.source = dict(kind="synthetic_nonzero_timing_only", seed=self.seed,
                           U_distribution=f"normal(0,{self.synthetic_u_std})",
                           V_distribution="uniform(-1/sqrt(in_features),+1/sqrt(in_features))")
        if adapter_path is not None:
            adapters, info = load_adapters(adapter_path)
            self.source = dict(kind="loaded_training_UV_timing_only", **info)
        elif adapters is not None:
            adapters = adapter_map_from_training(adapters)
            self.source = dict(kind="explicit_UV_mapping_timing_only")
        expected = {f"{i}.{name}" for i in range(32) for name in PROJECTIONS}
        if adapters is not None and set(adapters) != expected:
            raise ValueError(f"Expected 224 complete projections; missing={sorted(expected-set(adapters))}; "
                             f"extra={sorted(set(adapters)-expected)}")
        generator = torch.Generator(device="cpu").manual_seed(self.seed)
        setattr(model, _OWNER, self)
        try:
            for index, block in enumerate(layers):
                for name in PROJECTIONS:
                    key = f"{index}.{name}"
                    module = block.get_submodule(name)
                    if (getattr(module, "kind", None) != "single"
                            or getattr(module, "w_bits", None) != 2
                            or getattr(module, "a_bits", None) != 4):
                        raise ValueError(f"Expected single-scale exported W2A4 projection: {key}")
                    device = module.q2_packed.device
                    if device.type != "cuda":
                        raise ValueError("Install after moving the W2A4 model to CUDA")
                    shapes = {"U": (module.out_features, rank),
                              "V": (rank, module.in_features)}
                    if self.synthetic:
                        U = torch.empty(shapes["U"], dtype=torch.float32).normal_(
                            0., self.synthetic_u_std, generator=generator).bfloat16()
                        bound = 1. / math.sqrt(module.in_features)
                        V = torch.empty(shapes["V"], dtype=torch.float32).uniform_(
                            -bound, bound, generator=generator).bfloat16()
                        # Ensure the synthetic tensors contain no exact zeros,
                        # including the unlikely BF16-rounded random zero.
                        U.masked_fill_(U == 0, self.synthetic_u_std)
                        V.masked_fill_(V == 0, bound / 2.)
                    else:
                        U, V = (adapters[key][factor].detach() for factor in ("U", "V"))
                    for factor, tensor in (("U", U), ("V", V)):
                        if tuple(tensor.shape) != shapes[factor]:
                            raise ValueError(f"Unexpected {key}.{factor} shape {tuple(tensor.shape)}")
                        if not bool(torch.isfinite(tensor).all()):
                            raise ValueError(f"Nonfinite {key}.{factor}")
                    # Frozen independent storage; never mutate a training state
                    # or the exported W2A4 weight/scale/code tensors.
                    U = U.to(device=device, dtype=torch.bfloat16).contiguous().clone()
                    V = V.to(device=device, dtype=torch.bfloat16).contiguous().clone()
                    self.factors[key] = (U, V)
                    self._configured_params_count += U.numel() + V.numel()
                    self._configured_params_bytes += (U.numel() + V.numel()) * U.element_size()
                    original = module.forward
                    had_local = "forward" in module.__dict__
                    local_forward = module.__dict__.get("forward")

                    def forward(this, x, _original=original, _U=U, _V=V):
                        if x.dtype != torch.bfloat16:
                            raise TypeError("The independent branch requires the original BF16 input")
                        if torch.is_grad_enabled() and x.requires_grad:
                            raise RuntimeError("This controller is inference-only")
                        if self.count_calls:
                            self.forward_calls += 1
                        base_output = _original(x)
                        # Both matrix multiplications always execute, including
                        # when an imported trained factor happens to be zero.
                        residual = F.linear(F.linear(x, _V), _U)
                        return base_output + residual * (self.alpha / self.rank)

                    installed = types.MethodType(forward, module)
                    module.forward = installed
                    self.originals.append((module, had_local, local_forward, installed))
        except BaseException:
            self.close()
            raise

    @property
    def params_bytes(self):
        return 0 if self.closed else self._configured_params_bytes

    def set_count_calls(self, enabled, *, reset=False):
        """Enable only outside timed iterations to audit the full branch path."""
        if self.closed:
            raise RuntimeError("Independent LoRA controller is closed")
        self.count_calls = bool(enabled)
        if reset:
            self.forward_calls = 0

    def stats(self):
        return dict(closed=self.closed, rank=self.rank, alpha=self.alpha,
                    scaling=self.alpha / self.rank, dtype="bfloat16",
                    synthetic=self.synthetic, timing_only=True,
                    accuracy_or_numerical_equivalence_claimed=False,
                    source=self.source, projection_count=len(self.originals) if not self.closed else 224,
                    params_count=self._configured_params_count, params_bytes=self.params_bytes,
                    configured_params_bytes=self._configured_params_bytes,
                    params_registered_on_model=False, input="original_BF16_before_base_A4",
                    factors_folded_into_base=False, factors_quantized=False,
                    theta_applied=False, zero_branch_skipping=False,
                    expected_linear_calls_per_action=448,
                    count_calls=self.count_calls, forward_calls=self.forward_calls,
                    linear_calls=2 * self.forward_calls)

    def close(self):
        if self.closed:
            return
        for module, _, _, installed in self.originals:
            if not _same_method(module.forward, installed):
                raise RuntimeError("A wrapped forward changed; close LoRA before the W2A4 optimizer")
        for module, had_local, local_forward, _ in reversed(self.originals):
            if had_local:
                module.forward = local_forward
            else:
                del module.__dict__["forward"]
        self.originals.clear()
        self.factors.clear()
        if getattr(self.model, _OWNER, None) is self:
            delattr(self.model, _OWNER)
        self.closed = True


def install(model, rank=32, alpha=16., adapter_path=None, *, adapters=None, seed=7,
            synthetic_u_std=0.001, count_calls=False):
    """Attach all 224 independent BF16 branches after the W2A4 optimizer."""
    return Controller(model, rank=rank, alpha=alpha, adapter_path=adapter_path,
                      adapters=adapters, seed=seed, synthetic_u_std=synthetic_u_std,
                      count_calls=count_calls)
