"""Original frozen OFT model initialization, with explicit user paths."""
import os
import random
import sys
import types
from pathlib import Path

def seed_all(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def prediction_cfg(config, output):
    return types.SimpleNamespace(
        pretrained_checkpoint=config["checkpoint"], task_suite_name="libero_spatial", model_family="openvla",
        seed=7, load_in_4bit=False, load_in_8bit=False, use_l1_regression=True, use_diffusion=False,
        use_film=False, num_images_in_input=2, use_proprio=True, center_crop=True, num_open_loop_steps=8,
        local_log_dir=str(output), model_id=config["model_id"], model_revision=config["model_revision"],
        checkpoint_manifest=config["checkpoint_manifest"], required_suites=tuple(config.get("required_suites", ("libero_spatial",))),
    )

def initialize_teacher(config, output):
    import torch
    from ..models.oft import minimal_initialize
    from ..runtime.checks import verify_pinned_oft_sources
    repo = Path(config["oft_repo"]).resolve()
    custom = Path(config["custom_llama_path"]).resolve()
    verify_pinned_oft_sources(repo, custom)
    sys.path.insert(0, str(repo))
    cfg = prediction_cfg(config, output)
    model, head, proprio, noisy, processor, predict, metadata = minimal_initialize(
        repo, config["checkpoint"], cfg, custom)
    for component in (model, head, proprio, noisy):
        if component is not None:
            component.eval().requires_grad_(False)
    model.language_model.config.use_cache = False
    model.config.use_cache = False
    if hasattr(model.config, "text_config"):
        model.config.text_config.use_cache = False
    return cfg, model, head, proprio, processor, predict, metadata


def load_observations(config):
    from .runtime import observations
    from . import block_ops
    return observations(config, block_ops)
