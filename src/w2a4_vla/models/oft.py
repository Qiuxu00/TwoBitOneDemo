"""Restore the existing OFT W2A4 export without the original BF16 shards.

The 758 shared tensors provide all unquantized model components. Exactly the
224 language projection weights are absent; each is replaced from its packed
export. The pinned OFT model, bidirectional attention, image processing and
continuous action prediction definitions are unchanged.

This loader does not claim that deleted original BF16 shards were reverified.
It verifies the auxiliary files against the original download manifest, the
shared model identity, complete-marker hashes for every packed block, and the
full state-key coverage of the reconstructed model.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import types
from typing import Any, Dict, List, Optional, Tuple, Union


HERE = Path(__file__).resolve().parent
PROJECTIONS = (
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
)


def _digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _verify_auxiliary(checkpoint, assets, model_spec):
    """Check only the files actually used by this compact reconstruction."""
    manifest_path = Path(assets["checkpoint_manifest"])
    manifest = _read(manifest_path)
    if (manifest.get("repo"), manifest.get("revision")) != (
            assets["model_id"], assets["model_revision"]):
        raise ValueError("The original download manifest has another model identity")
    required = {
        "config.json", "dataset_statistics.json", "preprocessor_config.json",
        "processor_config.json", "tokenizer_config.json", "tokenizer.json",
        "tokenizer.model", "special_tokens_map.json", "model.safetensors.index.json",
    }
    for optional in ("added_tokens.json", "generation_config.json"):
        if (checkpoint / optional).is_file():
            required.add(optional)
    verified = {}
    for name in sorted(required):
        path = checkpoint / name
        entry = manifest.get("files", {}).get(name)
        if not path.is_file() or not isinstance(entry, dict):
            raise ValueError(f"Required compact-checkpoint file or manifest entry missing: {name}")
        sha = _digest(path)
        if path.stat().st_size != entry.get("bytes") or sha != entry.get("sha256"):
            raise ValueError(f"Compact-checkpoint file differs from original manifest: {name}")
        pinned_sha = model_spec["component_sha256"].get(name)
        if pinned_sha is not None and sha != pinned_sha:
            raise ValueError(f"Auxiliary file differs from the pinned joint model: {name}")
        verified[name] = {"bytes": path.stat().st_size, "sha256": sha}
    return {"manifest_sha256": _digest(manifest_path), "verified_files": verified,
            "full_bundle_verified": False,
            "note": "Original BF16 shards are not loaded or reverified; shared/export tensors are used."}


def _official_definitions(repo, relative, names, namespace, node_type, metadata):
    """Compile complete official definitions unchanged, as the existing loader does."""
    path = repo / relative
    source = path.read_text(encoding="utf-8")
    nodes = [node for node in ast.parse(source).body
             if isinstance(node, node_type) and node.name in names]
    if {node.name for node in nodes} != set(names):
        raise ValueError(f"Missing official definitions in {relative}")
    for node in nodes:
        raw = ast.get_source_segment(source, node)
        metadata["source_definitions"][f"{relative}:{node.name}"] = hashlib.sha256(raw.encode()).hexdigest()
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)


def _default_linear_factory():
    from w2a4_vla.quantization import ExportedLinear
    return ExportedLinear


def load_oft(assets, base, shared, output=None, device="cuda", linear_factory=None):
    """Return (cfg, model, head, proprio, processor, official_predict, metadata).

    ``assets`` is the existing assets JSON path or its dictionary. ``base`` is
    an unchanged completed export root with blocks/00/packed.pt through 31.
    ``linear_factory(record)`` may install a candidate inference module; the
    default is the historical resident matrix backend. Only trusted local
    torch checkpoint files are accepted by the caller's project workflow.
    """
    import numpy as np
    from PIL import Image
    import torch
    from accelerate import init_empty_weights
    from transformers.modeling_utils import no_init_weights

    assets = dict(assets) if isinstance(assets, dict) else _read(assets)
    checkpoint = Path(assets["checkpoint"]).resolve()
    repo = Path(assets["oft_repo"]).resolve()
    custom_llama = Path(assets["custom_llama_path"]).resolve()
    base, shared = Path(base).resolve(), Path(shared).resolve()
    sys.path.insert(0, str(repo))
    from w2a4_vla.runtime.checks import (JOINT_MODEL, LIBERO_SUITES, resolve_model_spec,
                                    verify_pinned_oft_sources, observation_normalization,
                                    verify_oft_attention)
    if assets["model_id"] != JOINT_MODEL:
        raise ValueError("This loader is limited to the existing four-suite OFT joint model")
    model_spec = resolve_model_spec(assets["model_id"], assets["model_revision"])
    metadata = {"loader": "shared_unquantized_plus_32_packed_blocks", "source_definitions": {},
                "pinned_runtime_sources": verify_pinned_oft_sources(repo, custom_llama),
                "checkpoint_identity": _verify_auxiliary(checkpoint, assets, model_spec),
                "packed_blocks": {}, "shared_path": str(shared), "base_path": str(base)}
    metadata["checkpoint_identity"].update(model_id=assets["model_id"],
                                           revision=assets["model_revision"])
    payload = torch.load(shared, map_location="cpu", weights_only=True)
    if (payload.get("model_id"), payload.get("model_revision")) != (
            assets["model_id"], assets["model_revision"]):
        raise ValueError("Shared weights belong to a different model/revision")
    metadata["shared_sha256"] = _digest(shared)
    metadata["shared_bytes"] = shared.stat().st_size

    # Install exactly the same noncausal Llama implementation as historical runs.
    import transformers.models.llama as llama_package
    module_name = "transformers.models.llama.modeling_llama"
    spec = importlib.util.spec_from_file_location(module_name, custom_llama)
    if spec is None or spec.loader is None:
        raise ImportError(custom_llama)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    setattr(llama_package, "modeling_llama", module)
    for name in ("prismatic", "prismatic.extern", "prismatic.extern.hf", "prismatic.training",
                 "prismatic.vla", "prismatic.models"):
        package = types.ModuleType(name)
        package.__path__ = [str(repo / Path(*name.split(".")))]
        sys.modules[name] = package
    from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
    from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
    from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor
    from prismatic.models.projectors import ProprioProjector
    from prismatic.vla.constants import (ACTION_DIM, NUM_ACTIONS_CHUNK, NormalizationType,
                                        ACTION_PROPRIO_NORMALIZATION_TYPE)
    from transformers import AutoTokenizer
    if (ACTION_DIM, NUM_ACTIONS_CHUNK) != (7, 8):
        raise ValueError("The existing OFT experiment requires action chunks of 8 by 7")

    config = OpenVLAConfig.from_pretrained(checkpoint, local_files_only=True)
    config._attn_implementation = "sdpa"
    config.text_config._attn_implementation = "sdpa"
    config.use_cache = config.text_config.use_cache = False
    # Keep nonpersistent rotary buffers real; only parameters are initialized
    # on meta. load_state_dict(assign=True) materializes the shared parameters.
    previous_dtype = torch.get_default_dtype()
    try:
        # Match from_pretrained(torch_dtype=bfloat16) during construction,
        # including cache buffers created with the default floating dtype.
        torch.set_default_dtype(torch.bfloat16)
        with no_init_weights(), init_empty_weights(include_buffers=False):
            model = OpenVLAForActionPrediction(config)
    finally:
        torch.set_default_dtype(previous_dtype)
    expected_missing = {f"language_model.model.layers.{i}.{name}.weight"
                        for i in range(32) for name in PROJECTIONS}
    index_weights = set(_read(checkpoint / "model.safetensors.index.json")["weight_map"])
    if set(payload["model"]) != index_weights - expected_missing:
        raise ValueError("Shared state does not exactly cover the original nonquantized model state")
    result = model.load_state_dict(payload["model"], strict=False, assign=True)
    if set(result.missing_keys) != expected_missing or result.unexpected_keys:
        raise ValueError(f"Unexpected compact model state coverage: {result}")
    del payload["model"]
    if len(model.language_model.model.layers) != 32:
        raise ValueError("This export requires all 32 language blocks")
    factory = linear_factory or _default_linear_factory()
    for i, block in enumerate(model.language_model.model.layers):
        directory = base / "blocks" / f"{i:02d}"
        path = directory / "packed.pt"
        marker = _read(directory / "complete.json")
        sha = _digest(path)
        if sha != marker.get("packed_sha256"):
            raise ValueError(f"Packed block {i} differs from its completion marker")
        exported = torch.load(path, map_location="cpu", weights_only=True)
        records = exported["projections"]
        if set(records) != set(PROJECTIONS):
            raise ValueError(f"Packed block {i} lacks the seven expected projections")
        for name in PROJECTIONS:
            record = records[name]
            original = block.get_submodule(name)
            if (record.get("kind"), record.get("w_bits"), record.get("a_bits")) != ("single", 2, 4):
                raise ValueError(f"Expected the existing single-stage W2A4 export: {i}/{name}")
            if (record["in_features"], record["out_features"]) != (
                    original.in_features, original.out_features):
                raise ValueError(f"Packed projection shape mismatch: {i}/{name}")
            parent_name, child_name = name.rsplit(".", 1)
            setattr(block.get_submodule(parent_name), child_name, factory(record))
        metadata["packed_blocks"][str(i)] = {"sha256": sha, "bytes": path.stat().st_size}
    for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
        if tensor.is_meta:
            raise ValueError(f"Model tensor was not restored: {name}")
    model.vision_backbone.set_num_images_in_input(2)
    model.norm_stats = _read(checkpoint / "dataset_statistics.json")
    keys = {suite: observation_normalization(model.norm_stats, {"suite": suite})[1]
            for suite in LIBERO_SUITES}
    metadata["normalization_keys_by_suite"] = keys
    metadata["attention"] = verify_oft_attention(model)

    head_namespace = {"__name__": __name__, "torch": torch, "nn": torch.nn,
                      "ACTION_DIM": ACTION_DIM, "NUM_ACTIONS_CHUNK": NUM_ACTIONS_CHUNK}
    _official_definitions(repo, "prismatic/models/action_heads.py",
                          {"MLPResNetBlock", "MLPResNet", "L1RegressionActionHead"},
                          head_namespace, ast.ClassDef, metadata)
    with no_init_weights(), init_empty_weights(include_buffers=False):
        head = head_namespace["L1RegressionActionHead"](
            input_dim=model.llm_dim, hidden_dim=model.llm_dim, action_dim=ACTION_DIM)
        proprio = ProprioProjector(llm_dim=model.llm_dim, proprio_dim=8)
    head.load_state_dict(payload["action_head"], strict=True, assign=True)
    proprio.load_state_dict(payload["proprio"], strict=True, assign=True)
    for component in (model, head, proprio):
        # Shared floating parameters already carry their original dtype.
        # Do not cast the model wholesale: rotary inverse frequencies must
        # retain the FP32 dtype explicitly chosen by the pinned constructor.
        component.eval().requires_grad_(False).to(device=device)
    del payload
    processor = PrismaticProcessor(
        PrismaticImageProcessor.from_pretrained(checkpoint, local_files_only=True),
        AutoTokenizer.from_pretrained(checkpoint, local_files_only=True))

    os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")
    try:
        tf.config.threading.set_intra_op_parallelism_threads(2)
        tf.config.threading.set_inter_op_parallelism_threads(2)
    except RuntimeError:
        # The existing observation loader may already have initialized TF CPU.
        pass
    tf.random.set_seed(7)
    helpers = dict(__name__=__name__, Any=Any, Dict=Dict, List=List, Optional=Optional,
                   Tuple=Tuple, Union=Union, np=np, torch=torch, tf=tf, Image=Image,
                   DEVICE=torch.device(device), OPENVLA_IMAGE_SIZE=224,
                   NormalizationType=NormalizationType,
                   ACTION_PROPRIO_NORMALIZATION_TYPE=ACTION_PROPRIO_NORMALIZATION_TYPE)
    _official_definitions(repo, "experiments/robot/openvla_utils.py",
                          {"resize_image_for_policy", "crop_and_resize", "center_crop_image",
                           "check_image_format", "normalize_proprio", "prepare_images_for_vla", "get_vla_action"},
                          helpers, ast.FunctionDef, metadata)
    cfg = types.SimpleNamespace(
        pretrained_checkpoint=str(checkpoint), task_suite_name="libero_spatial", model_family="openvla",
        seed=7, load_in_4bit=False, load_in_8bit=False, use_l1_regression=True, use_diffusion=False,
        use_film=False, num_images_in_input=2, use_proprio=True, center_crop=True, num_open_loop_steps=8,
        local_log_dir=str(output or HERE), model_id=assets["model_id"], model_revision=assets["model_revision"],
        checkpoint_manifest=assets["checkpoint_manifest"], required_suites=LIBERO_SUITES,
        unnorm_key=keys["libero_spatial"], initial_states_path="DEFAULT", num_steps_wait=10,
        env_img_res=256, use_wandb=False)
    metadata["shared_state_tensor_count"] = len(index_weights) - len(expected_missing)
    metadata["packed_projection_count"] = len(expected_missing)
    if output is not None:
        target = Path(output)
        target.mkdir(parents=True, exist_ok=True)
        (target / "compact_load_metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return cfg, model, head, proprio, processor, helpers["get_vla_action"], metadata


from w2a4_vla.runtime.checks import (SPATIAL_MODEL, JOINT_MODEL, LIBERO_SUITES, resolve_model_spec, verify_checkpoint_bundle, verify_pinned_oft_sources, observation_normalization)
digest = _digest

def minimal_initialize(repo, checkpoint, cfg, custom_llama_path):
    """Load actual OFT classes/functions while avoiding unrelated simulators.

    Function/class ASTs are compiled unchanged from the user's pinned official
    checkout. This changes import plumbing, not image, state, model or action
    computations. Source-file and individual definition hashes are recorded.
    """
    import importlib.util
    explicit_identity = hasattr(cfg, "model_id")
    model_id = getattr(cfg, "model_id", SPATIAL_MODEL)
    model_spec = resolve_model_spec(model_id, getattr(cfg, "model_revision", None))
    bundle_manifest = getattr(cfg, "checkpoint_manifest", None)
    if model_id == JOINT_MODEL and bundle_manifest is None:
        raise ValueError("The joint model requires a pinned checkpoint manifest for all components")
    pinned_sources = verify_pinned_oft_sources(repo, custom_llama_path) if model_id == JOINT_MODEL else None
    bundle_check = verify_checkpoint_bundle(checkpoint, bundle_manifest, model_id, model_spec["revision"]) if bundle_manifest else None
    from typing import Any, Dict, List, Optional, Tuple, Union
    import numpy as np
    from PIL import Image
    import torch
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.random.set_seed(cfg.seed)
    if custom_llama_path is not None:
        import transformers.models.llama as llama_package
        module_name = "transformers.models.llama.modeling_llama"
        spec = importlib.util.spec_from_file_location(module_name, custom_llama_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load the specified OFT attention source: {custom_llama_path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        setattr(llama_package, "modeling_llama", module)
    for name in ("prismatic", "prismatic.extern", "prismatic.extern.hf", "prismatic.training",
                 "prismatic.vla", "prismatic.models"):
        package = types.ModuleType(name)
        package.__path__ = [str(repo / Path(*name.split(".")))]
        sys.modules[name] = package
    from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
    from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
    from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor
    from prismatic.models.projectors import ProprioProjector
    from prismatic.vla.constants import (ACTION_DIM, NUM_ACTIONS_CHUNK, NormalizationType,
                                        ACTION_PROPRIO_NORMALIZATION_TYPE)
    from transformers import AutoTokenizer
    if (ACTION_DIM, NUM_ACTIONS_CHUNK) != (7, 8):
        raise ValueError("This run requires LIBERO's 8 by 7 action convention")
    checkpoint = Path(checkpoint)
    if not checkpoint.is_dir():
        raise ValueError("Minimal runtime requires the pinned checkpoint downloaded locally")
    metadata = {"loader": "unchanged_official_AST_without_simulator_entrypoints", "source_files": {},
                "source_definitions": {}, "checkpoint_auxiliary_files": {}}
    if explicit_identity:
        metadata["checkpoint_identity"] = bundle_check or {
            "model_id": model_id, "revision": model_spec["revision"],
            "component_step": model_spec["component_step"], "full_bundle_verified": False,
            "note": "Legacy spatial invocation without a download manifest",
        }
    if pinned_sources is not None:
        metadata["pinned_runtime_sources"] = pinned_sources

    def compile_definitions(relative, wanted, namespace, node_type):
        source_path = repo / relative
        source = source_path.read_text(encoding="utf-8")
        definitions = [node for node in ast.parse(source).body
                       if isinstance(node, node_type) and node.name in wanted]
        if {node.name for node in definitions} != set(wanted):
            raise ValueError(f"Required unchanged OFT definitions missing in {relative}")
        metadata["source_files"][relative] = digest(source_path)
        for node in definitions:
            raw = ast.get_source_segment(source, node)
            metadata["source_definitions"][f"{relative}:{node.name}"] = hashlib.sha256(raw.encode()).hexdigest()
        exec(compile(ast.Module(body=definitions, type_ignores=[]), str(source_path), "exec"), namespace)

    head_namespace = {"__name__": __name__, "torch": torch, "nn": torch.nn,
                      "ACTION_DIM": ACTION_DIM, "NUM_ACTIONS_CHUNK": NUM_ACTIONS_CHUNK}
    compile_definitions("prismatic/models/action_heads.py",
                        {"MLPResNetBlock", "MLPResNet", "L1RegressionActionHead"}, head_namespace, ast.ClassDef)
    helper_namespace = dict(
        __name__=__name__, Any=Any, Dict=Dict, List=List, Optional=Optional, Tuple=Tuple, Union=Union,
        np=np, torch=torch, tf=tf, Image=Image, DEVICE=torch.device("cuda:0"), OPENVLA_IMAGE_SIZE=224,
        NormalizationType=NormalizationType, ACTION_PROPRIO_NORMALIZATION_TYPE=ACTION_PROPRIO_NORMALIZATION_TYPE,
    )
    compile_definitions("experiments/robot/openvla_utils.py",
                        {"resize_image_for_policy", "crop_and_resize", "center_crop_image", "check_image_format",
                         "normalize_proprio", "prepare_images_for_vla", "get_vla_action"},
                        helper_namespace, ast.FunctionDef)
    for relative in ("prismatic/extern/hf/configuration_prismatic.py", "prismatic/extern/hf/modeling_prismatic.py",
                     "prismatic/extern/hf/processing_prismatic.py", "prismatic/training/train_utils.py",
                     "prismatic/vla/constants.py", "prismatic/models/projectors.py"):
        metadata["source_files"][relative] = digest(repo / relative)
    if custom_llama_path:
        metadata["custom_llama_sha256"] = digest(custom_llama_path)
    model_config = OpenVLAConfig.from_pretrained(checkpoint, local_files_only=True)
    model = OpenVLAForActionPrediction.from_pretrained(
        checkpoint, config=model_config, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
        local_files_only=True, attn_implementation="sdpa",
    ).eval().cuda()
    model.vision_backbone.set_num_images_in_input(2)
    model.norm_stats = json.loads((checkpoint / "dataset_statistics.json").read_text(encoding="utf-8"))
    required_suites = getattr(cfg, "required_suites", LIBERO_SUITES if cfg.task_suite_name == "all" else (cfg.task_suite_name,))
    if not set(required_suites).issubset(model_spec["suites"]):
        raise ValueError("The requested observation suites do not belong to this model")
    keys = {suite: observation_normalization(model.norm_stats, {"suite": suite})[1] for suite in required_suites}
    cfg.unnorm_key = keys[required_suites[0]]
    if explicit_identity:
        metadata["normalization_keys_by_suite"] = keys
    action_head = head_namespace["L1RegressionActionHead"](
        input_dim=model.llm_dim, hidden_dim=model.llm_dim, action_dim=ACTION_DIM,
    ).to(device="cuda", dtype=torch.bfloat16).eval()
    proprio = ProprioProjector(llm_dim=model.llm_dim, proprio_dim=8).to(device="cuda", dtype=torch.bfloat16).eval()
    for name, component in (("action_head", action_head), ("proprio_projector", proprio)):
        filename = f"{name}--{model_spec['component_step']}_checkpoint.pt"
        path = checkpoint / filename
        if not path.is_file():
            raise FileNotFoundError(f"Expected {model_id} checkpoint component: {path}")
        state = torch.load(path, map_location="cpu", weights_only=True)
        state = {key.removeprefix("module."): value for key, value in state.items()}
        component.load_state_dict(state, strict=True)
        metadata["checkpoint_auxiliary_files"][filename] = digest(path)
    processor = PrismaticProcessor(
        PrismaticImageProcessor.from_pretrained(checkpoint, local_files_only=True),
        AutoTokenizer.from_pretrained(checkpoint, local_files_only=True),
    )
    for filename in ("config.json", "dataset_statistics.json", "preprocessor_config.json", "tokenizer_config.json"):
        if (checkpoint / filename).is_file():
            metadata["checkpoint_auxiliary_files"][filename] = digest(checkpoint / filename)
    return model, action_head, proprio, None, processor, helper_namespace["get_vla_action"], metadata
