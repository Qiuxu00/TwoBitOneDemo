"""OFT-only safe normalization before an explicitly prepared LLM CUDA Graph.

API matches graph_llm: install(module), prepare, forward, stats, close.
For batch one, SDPA, no KV cache, and a full-length 2-D all-one attention
mask, the original OFT _update_causal_mask already returns None. Check that
condition OUTSIDE capture on every invocation, then pass None to graph_llm.
The torch.all GPU-to-CPU synchronization is included in forward latency.
Masks containing padding, other batch sizes, and other configurations retain
the exact original eager forward. Nothing silently discards a padding mask.

This applies only to the audited OFT custom_modeling_llama implementation;
it is not a general mask rewrite for arbitrary language models.
"""
from __future__ import annotations

from collections import Counter
import inspect
import threading

import torch

from . import graph_llm


class Controller:
    def __init__(self, module, *, max_graphs=4, warmup=3, strict=False):
        self.module = module
        self.original = module.forward
        self._signature = inspect.signature(self.original)
        self._graph = graph_llm.install(module, max_graphs=max_graphs, warmup=warmup, strict=strict)
        self._counts, self._fallbacks = Counter(), Counter()
        self._closed = False
        self._lock = threading.RLock()
        self._installed_forward = self.forward
        module.forward = self._installed_forward

    def _normalize(self, args, kwargs):
        if self._closed:
            raise RuntimeError("OFT graph controller is closed")
        if self._graph._capture_broken is not None:
            raise RuntimeError("CUDA graph preparation previously failed; restart the process. " +
                               self._graph._capture_broken)
        if self.module.training or torch.is_grad_enabled():
            return None, "training_or_gradients_enabled"
        config = getattr(self.module, "config", None)
        if getattr(config, "_attn_implementation", None) != "sdpa":
            return None, "attention_implementation_is_not_sdpa"
        bound = self._signature.bind(*args, **kwargs)
        bound.apply_defaults()
        values = bound.arguments
        if values.get("past_key_values") is not None or values.get("past_key_value") is not None:
            return None, "nonempty_KV_cache"
        use_cache = values.get("use_cache")
        if use_cache is None:
            use_cache = getattr(config, "use_cache", False)
        if use_cache is not False:
            return None, "use_cache_is_not_false"
        input_ids, embeds = values.get("input_ids"), values.get("inputs_embeds")
        if (input_ids is None) == (embeds is None):
            return None, "expected_exactly_one_of_input_ids_or_inputs_embeds"
        source = embeds if embeds is not None else input_ids
        expected_rank = 3 if embeds is not None else 2
        if not isinstance(source, torch.Tensor) or source.ndim != expected_rank:
            return None, "unexpected_input_rank"
        if source.shape[0] != 1 or source.shape[1] < 1:
            return None, "requires_batch_one_and_nonempty_sequence"
        mask = values.get("attention_mask")
        if not isinstance(mask, torch.Tensor) or mask.ndim != 2:
            return None, "attention_mask_is_not_2D_tensor"
        if tuple(mask.shape) != tuple(source.shape[:2]):
            return None, "attention_mask_batch_or_length_mismatch"
        if mask.device.type != "cuda" or mask.device != source.device:
            return None, "mask_and_input_must_share_CUDA_device"
        # Exactly the original all-one predicate. Deliberately synchronize on
        # every forward: a same-shape mask may acquire padding on the next call.
        self._counts["mask_all_checks"] += 1
        if not bool(torch.all(mask == 1)):
            return None, "attention_mask_contains_non_one_values"
        values["attention_mask"] = None
        self._counts["normalized_calls"] += 1
        return (bound.args, bound.kwargs), None

    def prepare(self, *args, **kwargs):
        with self._lock:
            self._counts["prepare_calls"] += 1
            normalized, reason = self._normalize(args, kwargs)
            if normalized is None:
                self._counts["prepare_skipped"] += 1
                self._fallbacks["prepare:" + reason] += 1
                return dict(status="oft_guard_fallback", reason=reason)
            normalized_args, normalized_kwargs = normalized
            return self._graph.prepare(*normalized_args, **normalized_kwargs)

    def forward(self, *args, **kwargs):
        with self._lock:
            self._counts["forward_calls"] += 1
            normalized, reason = self._normalize(args, kwargs)
            if normalized is None:
                self._counts["eager_calls"] += 1
                self._fallbacks["forward:" + reason] += 1
                return self.original(*args, **kwargs)
            normalized_args, normalized_kwargs = normalized
            return self._graph.forward(*normalized_args, **normalized_kwargs)

    def stats(self):
        with self._lock:
            result = self._graph.stats()
            result["graph_eager_count"] = result["eager_count"]
            result["eager_count"] += self._counts["eager_calls"]
            result["oft_mask_guard"] = dict(
                prepare_calls=self._counts["prepare_calls"],
                prepare_skipped=self._counts["prepare_skipped"],
                forward_calls=self._counts["forward_calls"],
                eager_calls=self._counts["eager_calls"],
                mask_all_checks=self._counts["mask_all_checks"],
                normalized_calls=self._counts["normalized_calls"],
                fallback_reasons=dict(self._fallbacks),
                mask_check_synchronization_in_forward_timing=True,
            )
            return result

    def close(self):
        with self._lock:
            if self._closed:
                return
            current = self.module.forward
            if (current is self._installed_forward or
                    (getattr(current, "__self__", None) is self and
                     getattr(current, "__func__", None) is Controller.forward)):
                self.module.forward = self.original
            self._graph.close()
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()


def install(module, *, max_graphs=4, warmup=3, strict=False):
    return Controller(module, max_graphs=max_graphs, warmup=warmup, strict=strict)
