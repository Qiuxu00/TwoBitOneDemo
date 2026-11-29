"""Frozen-original, no-rotation G64 W4A4 teacher with compact exact checkpoints."""
from __future__ import annotations

import copy
import gzip
import hashlib
import json
from pathlib import Path

import torch

from ..quantization.grouped_quantizer import GroupedQuantLinear, ExportedGroupedQuantLinear
from ..quantization.group_scale_quantizer import GroupScaleLowRankQuantLinear
from .teacher_protocol import PROJECTIONS, digest, payload_path, read_json

TEACHER_FORMAT = "grouped_g64_w4a4_teacher_v1"
PARAMETER_NAMES = ("weight_clip_logits", "activation_clip_logits", "lowrank_U", "lowrank_V", "log_scale_delta")


def tree_digest(value):
    def describe(obj):
        if torch.is_tensor(obj):
            raw = obj.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
            return {"shape": list(obj.shape), "dtype": str(obj.dtype), "sha256": hashlib.sha256(raw).hexdigest()}
        if isinstance(obj, dict):
            return {str(k): describe(v) for k, v in sorted(obj.items())}
        if isinstance(obj, (tuple, list)):
            return [describe(v) for v in obj]
        return obj
    return hashlib.sha256(json.dumps(describe(value), sort_keys=True, allow_nan=False).encode()).hexdigest()


def parameter_state(block):
    return {name + "." + key: getattr(block.get_submodule(name), key).detach().cpu().clone()
            for name in PROJECTIONS for key in PARAMETER_NAMES if hasattr(block.get_submodule(name), key)}


def restore_parameters(block, state):
    expected = {name + "." + key for name in PROJECTIONS for key in PARAMETER_NAMES
                if hasattr(block.get_submodule(name), key)}
    if set(state) != expected:
        raise ValueError("Incomplete or unexpected teacher parameter inventory")
    with torch.no_grad():
        for name in PROJECTIONS:
            module = block.get_submodule(name)
            # Recompute immutable LS endpoints from the calibrated W4 reference.
            if isinstance(module, GroupScaleLowRankQuantLinear):
                module.initialize_from_base(state[name + ".weight_clip_logits"].to(module.weight_reference.device),
                                            state[name + ".activation_clip_logits"].to(module.weight_reference.device))
            for key in PARAMETER_NAMES:
                if hasattr(module, key):
                    target, value = getattr(module, key), state[name + "." + key]
                    if target.shape != value.shape or target.dtype != value.dtype or not torch.isfinite(value).all():
                        raise ValueError("Invalid teacher parameter tensor")
                    target.copy_(value.to(target.device))


def make_trainable(original, stage, *, base_state=None, seed=7, index=0, device="cuda", row_chunk=128):
    if stage not in ("calibrate", "ls"):
        raise ValueError("Unknown teacher stage")
    block = copy.deepcopy(original).to(device).eval().requires_grad_(False)
    for j, name in enumerate(PROJECTIONS):
        source = block.get_submodule(name)
        options = dict(w_bits=4, a_bits=4, w_group_size=64, a_group_size=64,
                       hadamard_size=0, clip_init=.99, row_chunk=row_chunk)
        if stage == "calibrate":
            module = GroupedQuantLinear(source, **options)
        else:
            if base_state is None:
                raise ValueError("LS4 requires calibrated W4/A4 clips")
            module = GroupScaleLowRankQuantLinear(source, arm="LS", rank=8, alpha=8,
                seed=seed + index * 7 + j,
                base_weight_clip_logits=base_state[name + ".weight_clip_logits"].to(device),
                base_activation_clip_logits=base_state[name + ".activation_clip_logits"].to(device), **options)
        parent, leaf = name.rsplit(".", 1)
        setattr(block.get_submodule(parent), leaf, module)
    return block


def export_records(block):
    return {name: block.get_submodule(name).export_record() for name in PROJECTIONS}


def frozen_from_records(original, records, *, device="cuda", materialize=True):
    block = copy.deepcopy(original).cpu().eval().requires_grad_(False)
    if set(records) != set(PROJECTIONS):
        raise ValueError("Expected exactly seven projections")
    for name, record in records.items():
        if any(record.get(key) != value for key, value in
               dict(w_bits=4, a_bits=4, w_group_size=64, a_group_size=64, hadamard_size=0).items()):
            raise ValueError("Teacher is not strict no-rotation G64 W4A4")
        parent, leaf = name.rsplit(".", 1)
        setattr(block.get_submodule(parent), leaf, ExportedGroupedQuantLinear(record))
    block.to(device)
    if materialize:
        for name in PROJECTIONS:
            block.get_submodule(name).materialize_weight()
    return block


def read_checkpoint(path):
    with gzip.open(path, "rb") as stream:
        return torch.load(stream, map_location="cpu", weights_only=True)


def rebuild_records(original, checkpoint, *, device="cuda", row_chunk=128):
    if tree_digest(original.state_dict()) != checkpoint["original_block_sha256"]:
        raise ValueError("Teacher original source block differs")
    block = make_trainable(original, checkpoint["stage"], base_state=checkpoint["selected"],
        seed=checkpoint["seed"], index=checkpoint["block"], device=device, row_chunk=row_chunk)
    restore_parameters(block, checkpoint["selected"])
    records = export_records(block)
    if tree_digest(records) != checkpoint["export_records_sha256"]:
        raise ValueError("Compact checkpoint did not reconstruct exact exported W4/A4 records")
    return records


class GroupedTeacher:
    def __init__(self, root, *, allow_partial=False):
        self.root = Path(root)
        self.manifest = read_json(self.root / "manifest.json")
        m = self.manifest
        if (m.get("format") != TEACHER_FORMAT or (not allow_partial and m.get("complete") is not True)
                or m.get("weight_bits") != 4 or m.get("activation_bits") != 4
                or m.get("hadamard") != 0 or m.get("w_group") != 64 or m.get("a_group") != 64
                or not 1 <= len(m.get("blocks", [])) <= 32 or (not allow_partial and len(m["blocks"]) != 32)):
            raise ValueError("Teacher must be a complete strict G64 W4A4 artifact")
        self.rows = {row["block"]: row for row in m["blocks"]}
        if set(self.rows) != set(range(len(self.rows))):
            raise ValueError("Teacher block inventory mismatch")
        for row in self.rows.values():
            if digest(payload_path(self.root, row["file"])) != row["sha256"]:
                raise ValueError("Teacher checkpoint checksum mismatch")
        self.identity = dict(manifest_sha256=digest(self.root / "manifest.json"),
            language_projections=len(self.rows) * 7, action_head="original_precision", weight_bits=4, activation_bits=4,
            w_group=64, a_group=64, hadamard=0, method=m["stage"],
            model_id=m["model_id"], model_revision=m["model_revision"],
            residual_coordinate_system="original; no transformations",
            payload_sha256={str(i): row["sha256"] for i, row in self.rows.items()})

    def verify_original(self, layers):
        if len(layers) != 32:
            raise ValueError("Expected 32 original layers")
        for i in self.rows:
            layer = layers[i]
            if tree_digest(layer.state_dict()) != self.rows[i]["original_block_sha256"]:
                raise ValueError(f"Teacher source block {i} differs")

    def build_block(self, original, index):
        row = self.rows[index]
        path = payload_path(self.root, row["file"])
        if digest(path) != row["sha256"]:
            raise ValueError("Teacher checkpoint changed")
        checkpoint = read_checkpoint(path)
        if checkpoint["block"] != index or checkpoint["stage"] != self.manifest["stage"]:
            raise ValueError("Teacher checkpoint stage/index mismatch")
        device = self.manifest["reconstruction_device"]
        records = rebuild_records(original, checkpoint, device=device, row_chunk=self.manifest["row_chunk"])
        return frozen_from_records(original, records, device="cpu", materialize=False)

    def install_language_only(self, model):
        if len(self.rows) != 32:
            raise ValueError("Partial teacher cannot be installed for full evaluation")
        layers = model.language_model.model.layers
        self.verify_original(layers)
        for i in range(32):
            layers[i] = self.build_block(layers[i], i)
        return self.identity
