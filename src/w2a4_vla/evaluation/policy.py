"""Explicit assets and a deterministic policy context shared by both runners."""
from __future__ import annotations
import copy
import json
from pathlib import Path

from w2a4_vla.artifacts import verify
from w2a4_vla.runtime.checks import observation_normalization


def load_policy(assets_path, bundle, output, mode="packed", vision_graph=True):
    from w2a4_vla.runtime import configure_deterministic_runtime
    configure_deterministic_runtime()
    import numpy as np
    import torch
    from w2a4_vla.models.oft import load_oft
    assets_path, bundle = Path(assets_path).resolve(), Path(bundle).resolve()
    assets = json.loads(assets_path.read_text(encoding="utf-8"))
    for key in ("checkpoint", "checkpoint_manifest", "oft_repo", "custom_llama_path"):
        path = Path(assets[key]).expanduser()
        assets[key] = str(path if path.is_absolute() else (assets_path.parent / path).resolve())
    verify(bundle / "artifact_manifest.json", bundle)
    if not torch.cuda.is_available():
        raise RuntimeError("The pinned OFT runtime requires a CUDA GPU")
    np.random.seed(7)
    torch.manual_seed(7)
    torch.cuda.manual_seed_all(7)
    context = load_oft(assets, bundle, bundle / "shared_unquantized.pt", output)
    if mode == "matrix":
        from w2a4_vla.runtime.backend import install
        controller = install(context[1], "matrix")
    else:
        from w2a4_vla.runtime import install
        controller = install(context[1], weight_mode=mode, vision_graph=vision_graph)
    return context, controller, assets


def predict_observation(context, observation, suite, task_description):
    """Observation follows official OFT image/full_image+wrist_image+state keys."""
    cfg, model, head, proprio, processor, predict, _ = context
    cfg = copy.copy(cfg)
    cfg.task_suite_name, cfg.unnorm_key = observation_normalization(model.norm_stats, {"suite": suite})
    fresh = {name: observation[name].copy() for name in ("full_image", "wrist_image", "state")}
    return predict(cfg, model, processor, fresh, task_description,
                   action_head=head, proprio_projector=proprio)
