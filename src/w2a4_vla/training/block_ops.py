"""Unchanged numerical helpers from the executed research runtime."""
import copy
import os
import random
from ..runtime.checks import LIBERO_SUITES, observation_normalization

def configure_deterministic_runtime():
    """Require deterministic CUDA reductions and cuBLAS before model loading.

    cudnn.deterministic alone does not cover the quantizer's scatter_add_
    gradient accumulation. Unsupported nondeterministic operations must fail,
    never silently downgrade the exact checkpoint-continuation requirement.
    """
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # PyTorch 2.2 flash SDPA backward can still use atomic q-gradient
    # accumulation despite the global deterministic flag. Keep the author's
    # unchanged noncausal SDPA call, but force its mathematical backend.
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)

def move_tree(value, device, *, clone=False):
    import torch
    if isinstance(value, torch.Tensor):
        value = value.detach().to(device)
        return value.clone() if clone else value
    if isinstance(value, tuple):
        return tuple(move_tree(item, device, clone=clone) for item in value)
    if isinstance(value, list):
        return [move_tree(item, device, clone=clone) for item in value]
    if isinstance(value, dict):
        return {key: move_tree(item, device, clone=clone) for key, item in value.items()}
    return value

def hidden_output(result):
    return result[0] if isinstance(result, (tuple, list)) else result

def hidden_input(record):
    args, kwargs, _ = record
    return args[0] if args else kwargs["hidden_states"]

def advance_input(record, hidden):
    args, kwargs, valid = record
    args, kwargs = tuple(args), dict(kwargs)
    if args:
        args = (hidden.detach().cpu(), *args[1:])
    else:
        kwargs["hidden_states"] = hidden.detach().cpu()
    return args, kwargs, valid

def block_forward(block, record, device):
    args, kwargs, _ = record
    return hidden_output(block(*move_tree(args, device), **move_tree(kwargs, device)))

def masked_mse(actual, reference, valid):
    import torch
    if actual.shape != reference.shape or valid.shape != actual.shape[:2]:
        raise ValueError("Block state / valid-token mask shapes differ")
    actual, reference = actual.float(), reference.float()
    if not torch.isfinite(actual).all() or not torch.isfinite(reference).all():
        raise FloatingPointError("Non-finite current-block output")
    valid = valid.to(actual.device)
    if not valid.any():
        raise ValueError("No valid tokens for block reconstruction")
    return (actual[valid] - reference[valid]).square().mean()

def select_examples(pairs, count, balance_suites=False):
    """Prefer distinct demonstrations and tasks over consecutive video frames."""
    if count > len(pairs):
        raise ValueError(f"Requested {count} observations; only {len(pairs)} available")
    if balance_suites:
        groups = {suite: [pair for pair in pairs if pair[1].get("suite") == suite] for suite in LIBERO_SUITES}
        if sum(map(len, groups.values())) != len(pairs):
            raise ValueError("Balanced selection requires a valid suite in every observation")
        ordered = {suite: select_examples(group, len(group)) for suite, group in groups.items() if group}
        result = []
        for offset in range(max(map(len, ordered.values()), default=0)):
            for suite in LIBERO_SUITES:
                if suite in ordered and offset < len(ordered[suite]):
                    result.append(ordered[suite][offset])
                    if len(result) == count:
                        return result
        return result
    selected, selected_indices, seen_tasks, seen_demos = [], set(), set(), set()
    for criterion in ("task_description", "demo_id", None):
        for index, pair in enumerate(pairs):
            provenance = pair[1]
            if index in selected_indices:
                continue
            if criterion == "task_description" and provenance[criterion] in seen_tasks:
                continue
            if criterion == "demo_id" and provenance[criterion] in seen_demos:
                continue
            selected.append(pair)
            selected_indices.add(index)
            seen_tasks.add(provenance["task_description"])
            seen_demos.add(provenance["demo_id"])
            if len(selected) == count:
                return selected
    return selected

def prediction_config(cfg, norm_stats, provenance):
    """Use this observation's task statistics; never mutate shared base config."""
    suite, key = observation_normalization(norm_stats, provenance, cfg.task_suite_name)
    result = copy.copy(cfg)
    result.task_suite_name = suite
    result.unnorm_key = key
    return result
