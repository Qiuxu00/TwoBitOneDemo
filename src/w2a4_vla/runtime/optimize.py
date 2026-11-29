"""Install the verified OFT quantization and optional vision-graph adapters.

    controller = install(model, weight_mode="packed", vision_graph=True)
    with controller.preparing():
        # Run official predictions for each intended image-input signature.
        ...
    # Ordinary predictions only replay prepared graphs or execute eagerly.
    controller.close()

No forward path silently captures a graph. Preparation is explicit and must
finish before latency measurement. This API does not change the model's
weights, quantization formulas, attention settings, preprocessing or head.
Use an eval model and the existing inference-mode prediction entry. Do not
change model weights, methods or hooks while the controller is installed.
"""
from __future__ import annotations

from contextlib import contextmanager
import threading

from . import backend
from . import graph_llm


_OWNER_ATTRIBUTE = "_oft_cuda_optimization_controller"
_INSTALL_LOCK = threading.RLock()


def _same_method(left, right):
    return (left is right or
            (getattr(left, "__self__", None) is getattr(right, "__self__", None)
             and getattr(left, "__func__", None) is not None
             and getattr(left, "__func__", None) is getattr(right, "__func__", None)))


def _preflight(model, weight_mode, vision_graph):
    if weight_mode not in ("packed", "cached"):
        raise ValueError("weight_mode must be 'packed' or 'cached'")
    if type(vision_graph) is not bool:
        raise TypeError("vision_graph must be bool")
    if getattr(model, _OWNER_ATTRIBUTE, None) is not None:
        raise RuntimeError("OFT optimization is already installed; close its controller first")
    if model.training or model.language_model.training or model.vision_backbone.training:
        raise ValueError("Install optimization only on the existing eval-mode OFT model")
    # Reject a manual backend installation too, so closing this API cannot
    # leave an older quantization adapter hidden underneath the new one.
    for block in model.language_model.model.layers:
        for name in backend.PROJECTIONS:
            forward = block.get_submodule(name).forward
            function = getattr(forward, "__func__", forward)
            if getattr(function, "__module__", None) == backend.__name__:
                raise RuntimeError("A quantization backend is already installed; close it first")
    owner = getattr(model.vision_backbone.forward, "__self__", None)
    if isinstance(owner, graph_llm.Controller):
        raise RuntimeError("A vision graph controller is already installed; close it first")


class Controller:
    def __init__(self, model, *, weight_mode="packed", vision_graph=True,
                 max_vision_graphs=2, graph_warmup=3, strict_graph=True):
        if (type(max_vision_graphs) is not int or max_vision_graphs < 1
                or type(graph_warmup) is not int or graph_warmup < 1):
            raise ValueError("max_vision_graphs and graph_warmup must be positive integers")
        if type(strict_graph) is not bool:
            raise TypeError("strict_graph must be bool")
        self.model = model
        self.weight_mode = weight_mode
        self.backend_mode = "fused_reuse_workspace" if weight_mode == "packed" else "cached_reuse"
        self.vision_graph_enabled = vision_graph
        self.strict_graph = strict_graph
        self.backend = self.graph = None
        self.closed = False
        self._local = threading.local()
        self._preparing_sessions = 0
        self._installed_vision_forward = self._vision_forward
        with _INSTALL_LOCK:
            _preflight(model, weight_mode, vision_graph)
            setattr(model, _OWNER_ATTRIBUTE, self)
            try:
                self.backend = backend.install(model, self.backend_mode)
                if vision_graph:
                    self.graph = graph_llm.install(
                        model.vision_backbone, max_graphs=max_vision_graphs,
                        warmup=graph_warmup, strict=strict_graph)
                    model.vision_backbone.forward = self._installed_vision_forward
            except BaseException:
                try:
                    self.close()
                except BaseException:
                    pass  # Preserve the installation failure.
                raise

    def _assert_open(self):
        if self.closed:
            raise RuntimeError("OFT optimization controller is closed")

    def _vision_forward(self, *args, **kwargs):
        self._assert_open()
        if getattr(self._local, "prepare_depth", 0):
            prepared = self.graph.prepare(*args, **kwargs)
            if self.strict_graph and prepared["status"] != "ready":
                raise RuntimeError(f"Explicit vision preparation did not produce a ready graph: {prepared}")
        # graph.forward never prepares, compiles or captures. For an unseen
        # signature it executes the unchanged original vision forward.
        return self.graph.forward(*args, **kwargs)

    @contextmanager
    def preparing(self):
        """Explicitly permit graph preparation while official predictions run.

        The caller still uses the existing predict_one/official predict entry,
        which supplies inference_mode. With vision_graph=False this simply
        marks an ordinary untimed warmup region. Nesting is supported.
        """
        with _INSTALL_LOCK:
            self._assert_open()
            self._preparing_sessions += 1
            self._local.prepare_depth = getattr(self._local, "prepare_depth", 0) + 1
        try:
            yield self
        finally:
            with _INSTALL_LOCK:
                self._local.prepare_depth -= 1
                self._preparing_sessions -= 1

    @property
    def cached_weight_bytes(self):
        return 0 if self.backend is None else int(self.backend.cached_weight_bytes)

    @property
    def workspace_bytes(self):
        return 0 if self.backend is None else int(self.backend.workspace_bytes)

    def stats(self):
        """Graph pools are reported by graph stats, not added twice as weights."""
        return dict(weight_mode=self.weight_mode, backend=self.backend_mode, closed=self.closed,
                    vision_graph_enabled=self.vision_graph_enabled,
                    explicit_preparing_context=bool(getattr(self._local, "prepare_depth", 0)),
                    automatic_capture_in_ordinary_forward=False,
                    cached_weight_bytes=self.cached_weight_bytes,
                    workspace_bytes=self.workspace_bytes,
                    graph=self.graph.stats() if self.graph is not None else None,
                    memory_note="Graph pools are included in CUDA allocator totals; weight-cache bytes exclude graph pools")

    def close(self):
        """Release graphs first, then restore the original projection forwards."""
        with _INSTALL_LOCK:
            if self.closed:
                return
            if self._preparing_sessions:
                raise RuntimeError("Leave preparing() before closing OFT optimization")
            error = None
            if self.graph is not None:
                try:
                    if _same_method(self.model.vision_backbone.forward, self._installed_vision_forward):
                        # Let graph.close recognize its own method and restore
                        # the vision forward saved before installation.
                        self.model.vision_backbone.forward = self.graph.forward
                    self.graph.close()
                except BaseException as caught:
                    error = caught
            if self.backend is not None:
                try:
                    self.backend.close()
                except BaseException as caught:
                    if error is None:
                        error = caught
            if error is not None:
                raise error
            self.closed = True
            if getattr(self.model, _OWNER_ATTRIBUTE, None) is self:
                delattr(self.model, _OWNER_ATTRIBUTE)

    def __enter__(self):
        self._assert_open()
        return self

    def __exit__(self, *_exception):
        self.close()


def install(model, weight_mode="packed", vision_graph=True, *, max_vision_graphs=2,
            graph_warmup=3, strict_graph=True):
    """Use packed W2 or an explicit BF16 weight cache, plus optional vision graphs."""
    return Controller(model, weight_mode=weight_mode, vision_graph=vision_graph,
                      max_vision_graphs=max_vision_graphs, graph_warmup=graph_warmup,
                      strict_graph=strict_graph)
