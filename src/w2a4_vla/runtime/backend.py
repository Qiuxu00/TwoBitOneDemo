"""Reversible inference adapters for the unchanged single-scale W2A4 export.

matrix preserves historical on-demand decoding and F.linear shapes. fused
only changes A4 implementation; fused_reuse also shares identical inputs of
Q/K/V and gate/up within one block invocation. cached_reuse explicitly trades
the W2 memory benefit for dense BF16 residency; report it separately.
"""
from __future__ import annotations

import types
import threading
import torch
from torch.nn import functional as F
from .activation import fused_qdq
from .matmul import decode_weight_one_kernel


PROJECTIONS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
               "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")


class Controller:
    def __init__(self, model, mode):
        if mode not in ("matrix", "fused", "fused_reuse", "cached_reuse", "fused_reuse_workspace"):
            raise ValueError(mode)
        from w2a4_vla.quantization import activation as reference_activation
        from .weight_kernels import decode_weight as reference_decode
        self.mode = mode
        self.handles, self.originals, self.states, self.dense = [], [], [], {}
        self.workspaces = {}
        self._workspace_lock = threading.RLock()
        self._workspace_elements = max(
            b.get_submodule(n).in_features * b.get_submodule(n).out_features
            for b in model.language_model.model.layers for n in PROJECTIONS)
        self.closed = False
        reuse = "reuse" in mode
        try:
            for block in model.language_model.model.layers:
                state = {"active": False, "values": {}}
                self.states.append(state)
                if reuse:
                    def before(_module, _args, state=state):
                        if state["active"]:
                            raise RuntimeError("Reentrant use of the same decoder block is unsupported")
                        state["active"] = True
                        state["values"].clear()
                    def after(_module, _args, _result, state=state):
                        state["values"].clear()
                        state["active"] = False
                    self.handles.append(block.register_forward_pre_hook(before))
                    self.handles.append(block.register_forward_hook(after, always_call=True))
                for name in PROJECTIONS:
                    module = block.get_submodule(name)
                    if getattr(module, "kind", None) != "single":
                        raise ValueError("Only the selected single-scale W2A4 deployment is supported")
                    self.originals.append((module, module.forward))
                    if mode == "cached_reuse":
                        self.dense[id(module)] = decode_weight_one_kernel(module)
                    family = ("qkv" if name in PROJECTIONS[:3] else
                              "gate_up" if name in ("mlp.gate_proj", "mlp.up_proj") else None)

                    def forward(this, x, state=state, family=family):
                        if torch.is_grad_enabled() and x.requires_grad:
                            raise RuntimeError("This backend is inference-only")
                        if mode == "matrix":
                            return F.linear(reference_activation(x), reference_decode(this), this.bias)
                        quantized = None
                        if reuse and state["active"] and family is not None:
                            found = state["values"].get(family)
                            # Keep the actual input alive and check object identity,
                            # never a global address cache across model calls.
                            if found is not None and found[0] is x:
                                quantized = found[1]
                        if quantized is None:
                            groups = 4 if x.numel() == x.shape[-1] else 16
                            quantized = fused_qdq(x.contiguous(), groups_per_program=groups)
                            if reuse and state["active"] and family is not None:
                                state["values"][family] = (x, quantized)
                        if mode == "fused_reuse_workspace":
                            # Enqueue decode and GEMM together. Every stream owns
                            # a distinct scratch matrix; FIFO ordering preserves
                            # its contents until the preceding GEMM has read it.
                            with self._workspace_lock:
                                stream = torch.cuda.current_stream(x.device)
                                key = (x.device.index, stream.cuda_stream)
                                if key not in self.workspaces:
                                    self.workspaces[key] = torch.empty(
                                        self._workspace_elements, device=x.device, dtype=torch.bfloat16)
                                weight = self.workspaces[key][:this.out_features * this.in_features].view(
                                    this.out_features, this.in_features)
                                decode_weight_one_kernel(this, out=weight)
                                return F.linear(quantized, weight, this.bias)
                        weight = (self.dense[id(this)] if mode == "cached_reuse"
                                  else decode_weight_one_kernel(this))
                        return F.linear(quantized, weight, this.bias)
                    module.forward = types.MethodType(forward, module)
        except BaseException:
            self.close()
            raise

    @property
    def cached_weight_bytes(self):
        return sum(t.numel() * t.element_size() for t in self.dense.values())

    @property
    def workspace_bytes(self):
        return sum(t.numel() * t.element_size() for t in self.workspaces.values())

    def close(self):
        if self.closed:
            return
        for handle in self.handles:
            handle.remove()
        for module, original in self.originals:
            module.forward = original
        for state in self.states:
            state["values"].clear()
            state["active"] = False
        self.handles.clear()
        self.originals.clear()
        self.dense.clear()
        self.workspaces.clear()
        self.closed = True


def install(model, mode):
    return Controller(model, mode)
