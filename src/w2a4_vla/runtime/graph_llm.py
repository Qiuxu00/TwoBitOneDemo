"""Explicitly prepared, bounded CUDA Graph inference for an OFT module.

Usage (install the quantization backend first)::

    graph = install(model.language_model, max_graphs=4, warmup=3)
    with torch.inference_mode():
        graph.prepare(*captured_args, **captured_kwargs)  # NOT timed
        result = model.language_model(*captured_args, **captured_kwargs)
    report = graph.stats()
    graph.close()  # before closing/replacing the quantization backend

``forward`` NEVER captures, compiles, or warms up. Prepare every desired input
signature before starting measurement, then assert capture_count is unchanged.
Unknown signatures run eagerly, including signatures beyond max_graphs. There
is no LRU eviction or recapture during timing. Outputs are recursively cloned
on every replay; earlier returned HF outputs survive later replays unchanged.
These copies are part of measured inference and allocated memory.

The module, its weights, Python forward implementation, hooks, and configuration
must remain unchanged while installed. Cached decoding/mutable cache objects,
CPU tensor inputs, training, and gradient-enabled calls use the original eager
forward. All CUDA inputs must be on one device. Input-dependent Python control
flow cannot be captured and is explicitly reported as a preparation failure.
Independent graph pools plus a hard graph-count limit bound graph residency.
"""
from __future__ import annotations

from collections import Counter, OrderedDict
from dataclasses import fields, is_dataclass
import inspect
import threading
import time

import torch


class UnsupportedInput(ValueError):
    pass


def _typename(value):
    cls = type(value)
    return cls.__module__ + "." + cls.__qualname__


def _tree_key(value, tensors, seen, storages):
    """No tensor values/addresses enter the key; identity aliasing does."""
    if isinstance(value, torch.Tensor):
        if value.layout != torch.strided or value.device.type != "cuda":
            raise UnsupportedInput("Only strided CUDA tensor inputs are supported")
        if value.requires_grad:
            raise UnsupportedInput("Tensor input requires gradients")
        if any(s == 0 and n > 1 for s, n in zip(value.stride(), value.shape)):
            raise UnsupportedInput("Expanded/overlapping tensor input is unsupported")
        if value.is_conj() or value.is_neg():
            raise UnsupportedInput("Conjugate/negative tensor views are unsupported")
        alias = seen.get(id(value))
        if alias is not None:
            return ("tensor_alias", alias)
        storage = (value.device, value.untyped_storage().data_ptr())
        if value.numel() and storage in storages:
            raise UnsupportedInput("Distinct tensor inputs share storage; alias semantics need eager execution")
        storages.add(storage)
        index = len(tensors)
        seen[id(value)] = index
        tensors.append(value)
        return ("tensor", index, tuple(value.shape), tuple(value.stride()),
                str(value.dtype), str(value.device), str(value.layout))
    if value is None:
        return ("none",)
    if type(value) in (bool, int, str, bytes):
        return (_typename(value), value)
    if type(value) is float:
        return ("float", value.hex())
    if isinstance(value, (torch.dtype, torch.device)):
        return (_typename(value), str(value))
    if type(value) in (tuple, list):
        return (_typename(value), tuple(_tree_key(v, tensors, seen, storages) for v in value))
    if type(value) in (dict, OrderedDict):
        return (_typename(value), tuple((_tree_key(k, tensors, seen, storages),
                                        _tree_key(v, tensors, seen, storages))
                                       for k, v in value.items()))
    raise UnsupportedInput("Unsupported mutable/non-scalar input: " + _typename(value))


def _static_tree(value, copies, memo):
    if isinstance(value, torch.Tensor):
        if id(value) not in memo:
            static = torch.empty_strided(value.shape, value.stride(),
                                         dtype=value.dtype, device=value.device)
            static.copy_(value)
            memo[id(value)] = static
            copies.append(static)
        return memo[id(value)]
    if type(value) is tuple:
        return tuple(_static_tree(v, copies, memo) for v in value)
    if type(value) is list:
        return [_static_tree(v, copies, memo) for v in value]
    if type(value) in (dict, OrderedDict):
        return type(value)((k, _static_tree(v, copies, memo)) for k, v in value.items())
    return value


def _clone_output(value, memo=None):
    """Preserve HF ModelOutput dataclasses, named tuples, and ordinary trees."""
    if memo is None:
        memo = {}
    if isinstance(value, torch.Tensor):
        if id(value) not in memo:
            memo[id(value)] = value.clone(memory_format=torch.preserve_format)
        return memo[id(value)]
    if is_dataclass(value) and not isinstance(value, type):
        # HF ModelOutput is both a dataclass and an OrderedDict. Its constructor
        # restores attribute lookup, mapping lookup, and to_tuple correctly.
        return type(value)(**{f.name: _clone_output(getattr(value, f.name), memo)
                              for f in fields(value) if f.init})
    if isinstance(value, tuple) and hasattr(value, "_fields"):
        return type(value)(*(_clone_output(v, memo) for v in value))
    if type(value) is tuple:
        return tuple(_clone_output(v, memo) for v in value)
    if type(value) is list:
        return [_clone_output(v, memo) for v in value]
    if type(value) in (dict, OrderedDict):
        return type(value)((k, _clone_output(v, memo)) for k, v in value.items())
    if value is None or type(value) in (bool, int, float, str, bytes):
        return value
    raise UnsupportedInput("Unsupported output structure: " + _typename(value))


def _describe(value):
    if isinstance(value, torch.Tensor):
        return dict(shape=list(value.shape), stride=list(value.stride()),
                    dtype=str(value.dtype), device=str(value.device))
    if type(value) in (tuple, list):
        return [_describe(v) for v in value]
    if type(value) in (dict, OrderedDict):
        return {str(k): _describe(v) for k, v in value.items()}
    if value is None or type(value) in (bool, int, str):
        return value
    return repr(value)


def _output_bytes(value, seen=None):
    if seen is None:
        seen = set()
    if isinstance(value, torch.Tensor):
        if id(value) in seen:
            return 0
        seen.add(id(value))
        return value.numel() * value.element_size()
    if is_dataclass(value) and not isinstance(value, type):
        return sum(_output_bytes(getattr(value, f.name), seen) for f in fields(value))
    if isinstance(value, (tuple, list)):
        return sum(_output_bytes(v, seen) for v in value)
    if isinstance(value, dict):
        return sum(_output_bytes(v, seen) for v in value.values())
    return 0


class Controller:
    def __init__(self, module, *, max_graphs=4, warmup=3, strict=False):
        if max_graphs < 1 or warmup < 1:
            raise ValueError("max_graphs and warmup must be positive")
        self.module = module
        self.original = module.forward
        self.max_graphs, self.warmup, self.strict = max_graphs, warmup, strict
        self._signature = inspect.signature(self.original)
        self._graphs, self._records = {}, {}
        self._counts, self._fallbacks = Counter(), Counter()
        self._lock = threading.RLock()
        self._closed = False
        self._capture_broken = None
        self._last_event, self._last_stream = None, None
        self._device = None
        self._installed_forward = self.forward
        module.forward = self._installed_forward

    def _context(self):
        config = getattr(self.module, "config", None)
        names = ("use_cache", "output_attentions", "output_hidden_states",
                 "return_dict", "_attn_implementation", "pretraining_tp")
        config_key = tuple((name, repr(getattr(config, name, None))) for name in names)
        return (config_key, bool(torch.is_autocast_enabled()),
                str(torch.get_autocast_gpu_dtype()),
                bool(torch.backends.cuda.matmul.allow_tf32),
                bool(torch.backends.cudnn.allow_tf32),
                bool(torch.backends.cuda.flash_sdp_enabled()),
                bool(torch.backends.cuda.mem_efficient_sdp_enabled()),
                bool(torch.backends.cuda.math_sdp_enabled()),
                bool(torch.are_deterministic_algorithms_enabled()),
                str(torch.get_float32_matmul_precision()))

    def _key(self, args, kwargs):
        if self._closed:
            raise RuntimeError("Graph controller is closed")
        if self._capture_broken is not None:
            raise RuntimeError("CUDA graph preparation previously failed; restart the process. " + self._capture_broken)
        if self.module.training or torch.is_grad_enabled():
            raise UnsupportedInput("Graph inference requires eval mode and disabled gradients")
        bound = self._signature.bind(*args, **kwargs)
        bound.apply_defaults()
        inputs = bound.arguments
        if inputs.get("past_key_values") is not None or inputs.get("past_key_value") is not None:
            raise UnsupportedInput("Stateful KV cache inputs are unsupported")
        use_cache = inputs.get("use_cache")
        if use_cache is None:
            use_cache = getattr(getattr(self.module, "config", None), "use_cache", False)
        if use_cache:
            raise UnsupportedInput("use_cache=True is unsupported; do not change caller semantics")
        tensors = []
        key = (_tree_key((args, kwargs), tensors, {}, set()), self._context())
        if not tensors:
            raise UnsupportedInput("No CUDA tensor input")
        device = tensors[0].device
        if any(t.device != device for t in tensors):
            raise UnsupportedInput("Inputs span multiple CUDA devices")
        if self._device is not None and device != self._device:
            raise UnsupportedInput("This controller is bound to a different CUDA device")
        return key, tensors, device

    def _record(self, key, args, kwargs):
        if key not in self._records:
            self._records[key] = dict(key_index=len(self._records), status="unprepared",
                                      inputs=_describe(dict(args=args, kwargs=kwargs)),
                                      capture_count=0, replay_count=0, eager_count=0)
        return self._records[key]

    def prepare(self, *args, **kwargs):
        """Prepare one signature outside timing; return its diagnostic record."""
        with self._lock:
            self._counts["prepare_count"] += 1
            try:
                key, tensors, device = self._key(args, kwargs)
            except UnsupportedInput as error:
                self._counts["prepare_unsupported_count"] += 1
                if self.strict:
                    raise
                return dict(status="unsupported", reason=str(error))
            record = self._record(key, args, kwargs)
            if key in self._graphs or record["status"] == "capture_failed":
                return dict(record)
            if len(self._graphs) >= self.max_graphs:
                record.update(status="capacity_fallback", reason="max_graphs reached")
                return dict(record)
            self._device = device
            started = time.perf_counter()
            graph = None
            static_outputs = None
            with torch.cuda.device(device):
                torch.cuda.synchronize(device)
                allocated_before = torch.cuda.memory_allocated(device)
                reserved_before = torch.cuda.memory_reserved(device)
                try:
                    static_tensors = []
                    memo = {}
                    static_args = _static_tree(args, static_tensors, memo)
                    static_kwargs = _static_tree(kwargs, static_tensors, memo)
                    side = torch.cuda.Stream(device=device)
                    side.wait_stream(torch.cuda.current_stream(device))
                    with torch.cuda.stream(side), torch.no_grad():
                        for _ in range(self.warmup):
                            warm = self.original(*static_args, **static_kwargs)
                            del warm
                    torch.cuda.current_stream(device).wait_stream(side)
                    torch.cuda.synchronize(device)
                    # Fresh inputs after warmup, even if a forward mutated one.
                    for static, source in zip(static_tensors, tensors):
                        static.copy_(source)
                    torch.cuda.synchronize(device)
                    graph = torch.cuda.CUDAGraph()
                    self._counts["capture_attempt_count"] += 1
                    with torch.cuda.graph(graph, stream=side), torch.no_grad():
                        static_outputs = self.original(*static_args, **static_kwargs)
                    # Validate output reconstruction before accepting this graph.
                    durable = _clone_output(static_outputs)
                    output_bytes = _output_bytes(static_outputs)
                    del durable
                    torch.cuda.synchronize(device)
                    self._graphs[key] = dict(graph=graph, inputs=static_tensors,
                                             args=static_args, kwargs=static_kwargs,
                                             outputs=static_outputs)
                    self._counts["capture_count"] += 1
                    record.update(status="ready", capture_count=1,
                                  prepare_seconds=time.perf_counter() - started,
                                  output_tensor_bytes=output_bytes,
                                  allocated_delta_bytes=torch.cuda.memory_allocated(device) - allocated_before,
                                  reserved_delta_bytes=torch.cuda.memory_reserved(device) - reserved_before)
                except Exception as error:
                    self._counts["capture_failure_count"] += 1
                    record.update(status="capture_failed", reason=type(error).__name__ + ": " + str(error),
                                  prepare_seconds=time.perf_counter() - started)
                    self._capture_broken = record["reason"]
                    if graph is not None:
                        try:
                            graph.reset()
                        except Exception:
                            pass  # Preserve the original capture failure.
                    # A failed CUDA capture can leave older PyTorch allocators
                    # unusable. Never continue inference in this process after
                    # preparation has entered CUDA work and raised an error.
                    raise
            return dict(record)

    def _eager(self, reason, args, kwargs, record=None):
        self._counts["eager_count"] += 1
        self._fallbacks[reason] += 1
        if record is not None:
            record["eager_count"] += 1
        return self.original(*args, **kwargs)

    def forward(self, *args, **kwargs):
        """Replay or run eagerly. This method never captures or warms up."""
        with self._lock:
            try:
                key, tensors, device = self._key(args, kwargs)
            except UnsupportedInput as error:
                return self._eager(str(error), args, kwargs)
            record = self._record(key, args, kwargs)
            entry = self._graphs.get(key)
            if entry is None:
                return self._eager(record["status"], args, kwargs, record)
            stream = torch.cuda.current_stream(device)
            # Serialize shared static buffers across caller streams. Clones are
            # queued before the event, so later replay cannot overwrite them.
            if self._last_event is not None and stream.cuda_stream != self._last_stream:
                stream.wait_event(self._last_event)
            for static, source in zip(entry["inputs"], tensors):
                static.copy_(source, non_blocking=True)
            entry["graph"].replay()
            result = _clone_output(entry["outputs"])
            if self._last_event is None:
                self._last_event = torch.cuda.Event()
            self._last_event.record(stream)
            self._last_stream = stream.cuda_stream
            self._counts["replay_count"] += 1
            record["replay_count"] += 1
            return result

    def stats(self):
        with self._lock:
            result = {name: int(self._counts[name]) for name in
                      ("prepare_count", "prepare_unsupported_count", "capture_attempt_count",
                       "capture_count", "capture_failure_count", "replay_count", "eager_count")}
            result.update(max_graphs=self.max_graphs, graph_count=len(self._graphs),
                          closed=self._closed, fallback_reasons=dict(self._fallbacks),
                          capture_broken=self._capture_broken,
                          keys=[dict(record) for record in self._records.values()],
                          output_clone_included_in_forward=True,
                          automatic_capture_in_forward=False)
            return result

    def close(self):
        with self._lock:
            if self._closed:
                return
            current_forward = self.module.forward
            if (current_forward is self._installed_forward or
                    (getattr(current_forward, "__self__", None) is self and
                     getattr(current_forward, "__func__", None) is Controller.forward)):
                self.module.forward = self.original
            if self._device is not None:
                torch.cuda.synchronize(self._device)
            for entry in self._graphs.values():
                entry["graph"].reset()
            self._graphs.clear()
            self._last_event = None
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()


def install(module, *, max_graphs=4, warmup=3, strict=False):
    """Wrap one module, e.g. model.language_model or a selected decoder block."""
    return Controller(module, max_graphs=max_graphs, warmup=warmup, strict=strict)
