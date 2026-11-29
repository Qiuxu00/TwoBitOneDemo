"""Fail closed if the installed language attention changes OFT semantics."""
import ast
import hashlib
import inspect
import json
from pathlib import Path
import re
import textwrap

LIBERO_SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
SPATIAL_MODEL = "moojink/openvla-7b-oft-finetuned-libero-spatial"
JOINT_MODEL = "moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10"
MODEL_SPECS = {
    SPATIAL_MODEL: {"revision": "6d0231af0e48c5985f1ff86908f4674b84bc049b", "component_step": 150000,
                    "suites": ("libero_spatial",), "component_sha256": {
                        "action_head--150000_checkpoint.pt": "809858636cf0a65009dd567d2f4e116249442790f02b8fe31f24500ea6118908",
                        "proprio_projector--150000_checkpoint.pt": "438d28e81e125166d0771762424aaf017de3a8daaebde06a5cb71157e62b3bf3",
                        "dataset_statistics.json": "3f8b7854c8634ea6ccfd6ef6b8f983e3b30b067c2cdaf690b152c0899d5d9282"}},
    JOINT_MODEL: {"revision": "638918f3d1c2e43a39a8a20772bdb8b91835e4b7", "component_step": 300000,
                  "suites": LIBERO_SUITES, "component_sha256": {
                      "action_head--300000_checkpoint.pt": "f9647226ca9a1ee64ff8ed1ec380c89110afc6fc2bf6d0ae463cc4023165b4dc",
                      "proprio_projector--300000_checkpoint.pt": "1792c6e19381d3c7c814e2d49836a855d3a38b0693919416f52b3c5af39505c8",
                      "dataset_statistics.json": "6ec6ef68d0d5bae4cb5f9fc9acb715a22b9f4545e9e9b300d0d88695cd7afec3"}},
}
PINNED_OFT_SOURCES = {
    "experiments/robot/openvla_utils.py": "eed754d7c5f9821aae2fe0531dbe01df8c11df0d5c79b4aeeb9bb4452124bdf5",
    "prismatic/vla/constants.py": "5b53c3a07cf1ed27bf94a88da9929e82818792d6fdc32343d133afea1a0acf3d",
    "prismatic/models/action_heads.py": "8e42df65d6407d64d47457286d9be05466d25d8a0f094aa9dfb90de84a9aa7cc",
    "prismatic/models/projectors.py": "3ac1ef82215b30792bdaf9c980cf8b93046dec1b220597cfc0f536bfe5ebdf42",
    "prismatic/extern/hf/modeling_prismatic.py": "b5431a074c0025a12e46dc954a5e18d1d73477babb5ae42e3a12ab4b907f33a6",
    "prismatic/extern/hf/configuration_prismatic.py": "68cc5ae34f1b46af3168d8d479cb81bb776965653453fd904aa8eefb6c8f9f68",
    "prismatic/extern/hf/processing_prismatic.py": "2474a5c3fdd4ff15234924636dc0ead6419c89f49699193be47dbb87510a5425",
    "prismatic/training/train_utils.py": "6ecc95436fde63ce023e2ba7151826d96a915b5d5c2ec5698750022580b0e7b3",
}
PINNED_CUSTOM_LLAMA_SHA256 = "3aac24cec583a6ef5f60b6ec634a8bd3c8377784c5c63c8cc14cb6790554c52e"


def verify_pinned_oft_sources(repo, custom_llama_path):
    if custom_llama_path is None:
        raise ValueError("The joint model requires the pinned custom noncausal attention source")
    hashes = {}
    for name, expected in PINNED_OFT_SOURCES.items():
        actual = hashlib.sha256((Path(repo) / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"OFT source differs from the pinned e4287e9 implementation: {name}")
        hashes[name] = actual
    actual_llama = hashlib.sha256(Path(custom_llama_path).read_bytes()).hexdigest()
    if actual_llama != PINNED_CUSTOM_LLAMA_SHA256:
        raise ValueError("Custom attention source differs from the accepted noncausal OFT implementation")
    return {"source_revision": "e4287e94541f459edc4feabc4e181f537cd569a8", "source_files": hashes,
            "custom_llama_sha256": actual_llama}


def resolve_model_spec(model_id, revision=None):
    if model_id not in MODEL_SPECS:
        raise ValueError(f"Unregistered model identity: {model_id}")
    spec = MODEL_SPECS[model_id]
    if revision is not None and revision != spec["revision"]:
        raise ValueError(f"Model revision is not the pinned revision for {model_id}")
    return {"model_id": model_id, **spec}


def observation_normalization(norm_stats, provenance, fallback_suite=None):
    """Resolve one observation's suite without carrying a previous sample's key."""
    suite = provenance.get("suite", fallback_suite)
    if suite not in LIBERO_SUITES:
        raise ValueError(f"Observation must identify exactly one LIBERO suite: {suite}")
    allowed = (suite, suite + "_no_noops")
    key = provenance.get("normalization_key")
    if key is not None and key not in allowed:
        raise ValueError(f"Normalization key {key} belongs to another suite than {suite}")
    if key is None:
        key = next((candidate for candidate in allowed if candidate in norm_stats), None)
    if key not in norm_stats:
        raise ValueError(f"Checkpoint has no normalization statistics for {suite}: {key}")
    if not isinstance(norm_stats[key], dict) or not {"action", "proprio"}.issubset(norm_stats[key]):
        raise ValueError(f"Normalization statistics lack action/proprio fields: {key}")
    return suite, key


def verify_checkpoint_bundle(checkpoint, manifest_path, model_id, revision=None):
    """Hash every loaded model/processor component against one pinned download.

    The downloader manifest is the trusted record produced from one model
    repository/revision. Mixing a backbone, head, projector or normalization
    file from another checkpoint is rejected before model construction.
    """
    checkpoint, manifest_path = Path(checkpoint).resolve(), Path(manifest_path).resolve()
    spec = resolve_model_spec(model_id, revision)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("repo") != model_id or manifest.get("revision") != spec["revision"]:
        raise ValueError("Checkpoint manifest repository/revision differs from the requested model")
    files = manifest.get("files", {})
    index_name = "model.safetensors.index.json"
    index_path = checkpoint / index_name
    required = {
        "config.json", "dataset_statistics.json", "preprocessor_config.json", "processor_config.json",
        "tokenizer_config.json", "tokenizer.json", "tokenizer.model", "special_tokens_map.json", index_name,
        f"action_head--{spec['component_step']}_checkpoint.pt",
        f"proprio_projector--{spec['component_step']}_checkpoint.pt",
    }
    for name in ("added_tokens.json", "generation_config.json"):
        if (checkpoint / name).exists():
            required.add(name)
    index = json.loads(index_path.read_text(encoding="utf-8"))
    weights = index.get("weight_map", {})
    if not weights:
        raise ValueError("Checkpoint weight index is empty")
    projection_pattern = re.compile(
        r"^language_model\.model\.layers\.(\d+)\.(self_attn\.[qkvo]_proj|mlp\.(gate|up|down)_proj)\.weight$"
    )
    projection_names = {name for name in weights if projection_pattern.fullmatch(name)}
    expected_names = {f"language_model.model.layers.{block}.{projection}.weight" for block in range(32)
                      for projection in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                                         "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")}
    if projection_names != expected_names:
        raise ValueError("Checkpoint index does not contain the expected 32 by 7 language matrices")
    if not any(name.startswith("vision_backbone.") for name in weights) or not any(name.startswith("projector.") for name in weights):
        raise ValueError("Checkpoint index must include the vision backbone and vision projector")
    required.update(weights.values())
    verified = {}
    for name in sorted(required):
        path = (checkpoint / name).resolve()
        if not path.is_relative_to(checkpoint) or not path.is_file():
            raise ValueError(f"Required checkpoint file missing or outside its directory: {name}")
        entry = files.get(name)
        if not isinstance(entry, dict) or not re.fullmatch(r"[0-9a-f]{64}", str(entry.get("sha256", ""))):
            raise ValueError(f"Required checkpoint file lacks a trusted SHA256: {name}")
        expected_component = spec["component_sha256"].get(name)
        if expected_component is not None and entry["sha256"] != expected_component:
            raise ValueError(f"Checkpoint head/projector/statistics belongs to another pinned model: {name}")
        if path.stat().st_size != entry.get("bytes"):
            raise ValueError(f"Checkpoint component size differs from the pinned manifest: {name}")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != entry["sha256"]:
            raise ValueError(f"Checkpoint component SHA256 differs from the pinned manifest: {name}")
        verified[name] = {"bytes": path.stat().st_size, "sha256": digest.hexdigest()}
    norm_stats = json.loads((checkpoint / "dataset_statistics.json").read_text(encoding="utf-8"))
    normalization_keys = {suite: observation_normalization(norm_stats, {"suite": suite})[1]
                          for suite in spec["suites"]}
    return {"model_id": model_id, "revision": spec["revision"], "component_step": spec["component_step"],
            "full_bundle_verified": True,
            "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            "verified_files": verified, "language_projection_count": len(projection_names),
            "normalization_keys_by_suite": normalization_keys}


def has_explicit_noncausal_sdpa(source):
    tree = ast.parse(textwrap.dedent(source))
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Attribute)
             and node.func.attr == "scaled_dot_product_attention"]
    return bool(calls) and all(
        any(keyword.arg == "is_causal" and isinstance(keyword.value, ast.Constant)
            and keyword.value.value is False for keyword in call.keywords)
        for call in calls
    )


def verify_oft_attention(model):
    """Require the author's SDPA class and its explicit bidirectional call.

    Upstream Transformers uses the SAME class name, so checking the class name
    alone is insufficient. Inspect the executed forward method as well.
    """
    language = model.language_model
    layers = language.model.layers
    if len(layers) != language.config.num_hidden_layers:
        raise ValueError("Language layer count does not match its configuration")
    if getattr(language.config, "pretraining_tp", 1) != 1:
        raise ValueError("pretraining_tp must be 1; sliced functional linears bypass activation quantizers")
    classes = {type(layer.self_attn) for layer in layers}
    if not classes or any(cls.__name__ != "LlamaSdpaAttention" for cls in classes):
        raise RuntimeError(f"Expected OFT LlamaSdpaAttention in every layer; found {[cls.__name__ for cls in classes]}")
    implementations = []
    for cls in classes:
        forward = inspect.unwrap(cls.forward)
        source = inspect.getsource(forward)
        if not has_explicit_noncausal_sdpa(source):
            raise RuntimeError("LlamaSdpaAttention lacks the required explicit is_causal=False; install the author's OFT Transformers fork")
        source_file = Path(inspect.getsourcefile(forward)).resolve()
        implementations.append({
            "class": cls.__name__, "module": cls.__module__,
            "source_file": str(source_file),
            "source_file_sha256": hashlib.sha256(source_file.read_bytes()).hexdigest(),
            "forward_sha256": hashlib.sha256(source.encode()).hexdigest(),
            "explicit_noncausal_sdpa": True,
        })
    return {"language_layer_count": len(layers), "pretraining_tp": 1,
            "attention_implementations": sorted(implementations, key=lambda item: item["module"]),
            "automatic_implementation_switch": False}
