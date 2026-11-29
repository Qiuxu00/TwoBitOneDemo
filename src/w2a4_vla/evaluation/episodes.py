"""Pinned official LIBERO episode definitions and action tracing."""
import ast
from collections import deque
from enum import Enum
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import random
import types
import traceback
from typing import Any, Dict, List, Optional, Tuple, Union
from w2a4_vla.artifacts import sha256 as digest

def append_jsonl(path, row):
    with Path(path).open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(row, allow_nan=False)+'\n')

OFFICIAL_EPISODE_SOURCES = {
    "experiments/robot/libero/run_libero_eval.py": "701a20b6ca2942aa36e0e7d567b25647268b936a23af79c5893534f10bec7802",
    "experiments/robot/libero/libero_utils.py": "489c16dc8220845b2936ddb81aafd7469061d2009b0edddb2f85703bc51a204f",
    "experiments/robot/robot_utils.py": "93541b01edd4de49fcc9a1d9249e11fea008b9502fd755096503aaec93773da0",
}

def compile_official_runtime(repo, get_vla_action, components, np, torch):
    """Select unchanged definitions, avoiding unrelated training entrypoints."""
    namespace = dict(__name__=__name__, Any=Any, Dict=Dict, List=List, Optional=Optional,
                     Tuple=Tuple, Union=Union, np=np, torch=torch, os=os, random=random,
                     math=math, deque=deque, Enum=Enum, GenerateConfig=types.SimpleNamespace,
                     NUM_ACTIONS_CHUNK=8, logger=logging.getLogger("rs_closed_loop"),
                     get_vla_action=get_vla_action,
                     resize_image_for_policy=get_vla_action.__globals__["resize_image_for_policy"], **components)
    metadata = {"source_files": {}, "source_definitions": {},
                "method": "unchanged_official_AST_definitions_with_explicit_import_dependencies"}

    def compile_selected(relative, wanted):
        path = Path(repo) / relative
        if digest(path) != OFFICIAL_EPISODE_SOURCES[relative]:
            raise ValueError(f"Official episode source differs from pinned OFT: {relative}")
        source = path.read_text(encoding="utf-8")
        nodes = []
        for node in ast.parse(source).body:
            name = node.name if isinstance(node, (ast.FunctionDef, ast.ClassDef)) else None
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
            if name in wanted:
                nodes.append(node)
                metadata["source_definitions"][f"{relative}:{name}"] = hashlib.sha256(
                    ast.get_source_segment(source, node).encode()).hexdigest()
        if len(nodes) != len(wanted):
            raise ValueError(f"Required official episode definitions missing: {relative}")
        metadata["source_files"][relative] = digest(path)
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)

    compile_selected("experiments/robot/robot_utils.py", {
        "MODEL_IMAGE_SIZES", "set_seed_everywhere", "get_image_resize_size", "get_action",
        "normalize_gripper_action", "invert_gripper_action"})
    compile_selected("experiments/robot/libero/libero_utils.py", {
        "get_libero_env", "get_libero_dummy_action", "get_libero_image", "get_libero_wrist_image", "quat2axisangle"})
    compile_selected("experiments/robot/libero/run_libero_eval.py", {
        "TaskSuite", "TASK_MAX_STEPS", "log_message", "prepare_observation", "process_action", "run_episode"})
    if namespace["TASK_MAX_STEPS"]["libero_spatial"] != 220:
        raise ValueError("Official spatial step limit changed")
    return types.SimpleNamespace(**namespace), metadata

class EpisodeLog:
    def __init__(self, stream):
        self.stream, self.errors = stream, []

    def write(self, text):
        if "Episode error:" in text:
            self.errors.append(text.strip())
        return self.stream.write(text)

    def flush(self):
        self.stream.flush()

class ActionTrace:
    def __init__(self, official, path, np):
        self.namespace = official.run_episode.__globals__
        self.path, self.np = path, np
        self.policy_calls = self.wait_steps = self.policy_steps = 0
        self.last_done = False

    def __enter__(self):
        self.original = self.namespace["get_action"]

        def traced(*args, **kwargs):
            result = self.original(*args, **kwargs)
            actions = self.np.asarray(result, dtype=self.np.float64)
            if actions.shape != (8, 7) or not self.np.isfinite(actions).all():
                raise ValueError("Official policy did not return a finite 8 by 7 action chunk")
            append_jsonl(self.path, {"event": "raw_policy_action_chunk", "policy_call": self.policy_calls,
                                    "environment_steps_before_prediction": self.wait_steps + self.policy_steps,
                                    "actions": actions.tolist(), "units": "official_unnormalized_action_units"})
            self.policy_calls += 1
            return result

        self.namespace["get_action"] = traced
        return self

    def __exit__(self, *_):
        self.namespace["get_action"] = self.original

class TracedEnvironment:
    def __init__(self, env, trace):
        self.env, self.trace = env, trace

    def __getattr__(self, name):
        return getattr(self.env, name)

    def step(self, action):
        trace = self.trace
        actual = trace.np.asarray(action, dtype=trace.np.float64).copy()
        if actual.shape != (7,) or not trace.np.isfinite(actual).all():
            raise ValueError("Invalid environment action")
        step = trace.wait_steps + trace.policy_steps
        phase = "policy" if trace.policy_calls else "stabilization"
        try:
            result = self.env.step(action)
        except Exception:
            append_jsonl(trace.path, {"event": "environment_step_error", "step": step,
                                     "phase": phase, "action": actual.tolist(), "traceback": traceback.format_exc()})
            raise
        if phase == "policy":
            trace.policy_steps += 1
        else:
            trace.wait_steps += 1
        trace.last_done = bool(result[2])
        append_jsonl(trace.path, {"event": "executed_environment_action", "step": step,
                                 "phase": phase, "action": actual.tolist(),
                                 "done": trace.last_done, "reward": float(result[1])})
        return result

def initial_state_digest(state):
    import numpy as np
    value = np.ascontiguousarray(state)
    result = hashlib.sha256(str((value.shape, value.dtype.str)).encode())
    result.update(value.tobytes())
    return result.hexdigest()

def write_video(path, frames):
    import imageio.v2 as imageio
    if len(frames) == 0:
        raise ValueError("No policy frames are available for the requested MP4")
    path = Path(path)
    temporary = path.with_name(path.stem + ".tmp.mp4")
    with imageio.get_writer(temporary, fps=30) as writer:
        for frame in frames:
            writer.append_data(frame)
    with imageio.get_reader(temporary) as reader:
        if reader.count_frames() != len(frames):
            raise ValueError("Encoded MP4 frame count differs from the actual policy rollout")
    os.replace(temporary, path)
