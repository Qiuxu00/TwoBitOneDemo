"""Differentiable continuous OFT actions derived from the pinned official AST.

No installed model methods or source files are mutated.  A small proxy binds
three checked function adaptations, retaining the official preprocessing,
patch layout, action-token slice and regression head computation verbatim.
"""
from __future__ import annotations

import ast
import hashlib
import inspect
import textwrap
import types


def _compile_adapted(function, transform):
    original = getattr(function, "__func__", function)
    source = textwrap.dedent(inspect.getsource(original))
    tree = ast.parse(source)
    definition = tree.body[0]
    if not isinstance(definition, ast.FunctionDef) or definition.decorator_list:
        raise ValueError("Expected an undecorated official function")
    tree = transform.visit(tree)
    transform.check()
    namespace = dict(original.__globals__)
    exec(compile(ast.fix_missing_locations(tree), "<lora_continuous_action_adapter>", "exec"), namespace)
    return namespace[original.__name__], {
        "official_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "adapted_ast_sha256": hashlib.sha256(ast.dump(tree).encode()).hexdigest(),
        "changes": transform.counts,
    }


class _Helper(ast.NodeTransformer):
    def __init__(self):
        self.counts = {"inference_context_removed": 0, "return_tensor": 0}

    def visit_With(self, node):
        self.generic_visit(node)
        if len(node.items) == 1 and ast.unparse(node.items[0].context_expr) == "torch.inference_mode()":
            self.counts["inference_context_removed"] += 1
            return node.body
        return node

    def visit_Return(self, node):
        if ast.unparse(node.value) == "[action[i] for i in range(len(action))]":
            self.counts["return_tensor"] += 1
            return ast.copy_location(ast.Return(value=ast.Name(id="action", ctx=ast.Load())), node)
        return node

    def check(self):
        if self.counts != {"inference_context_removed": 1, "return_tensor": 1}:
            raise ValueError(f"Official helper structure changed: {self.counts}")


class _Regression(ast.NodeTransformer):
    def __init__(self):
        self.counts = {"continuous_numpy_conversion_removed": 0}

    def visit_Assign(self, node):
        if (len(node.targets) == 1 and ast.unparse(node.targets[0]) == "normalized_actions"
                and ast.unparse(node.value) == "normalized_actions.float().cpu().detach().numpy()"):
            self.counts["continuous_numpy_conversion_removed"] += 1
            node.value = ast.parse("normalized_actions.float()", mode="eval").body
        return node

    def check(self):
        if self.counts != {"continuous_numpy_conversion_removed": 1}:
            raise ValueError(f"Official regression structure changed: {self.counts}")


class _Prediction(ast.NodeTransformer):
    def __init__(self):
        self.counts = {"return_normalized_instead_of_unnormalized": 0}

    def visit_Assign(self, node):
        if (len(node.targets) == 1 and ast.unparse(node.targets[0]) == "actions"
                and ast.unparse(node.value) == "self._unnormalize_actions(normalized_actions, unnorm_key)"):
            self.counts["return_normalized_instead_of_unnormalized"] += 1
            node.value = ast.Name(id="normalized_actions", ctx=ast.Load())
        return node

    def check(self):
        if self.counts != {"return_normalized_instead_of_unnormalized": 1}:
            raise ValueError(f"Official prediction structure changed: {self.counts}")


class ContinuousActionPath:
    def __init__(self, model, official_get_vla_action):
        self.model = model
        # The strict layerwise restore wraps the official helper only to measure
        # loading memory.  Resolve that known closure without changing the wrapper.
        if official_get_vla_action.__name__ == "tracked_prediction":
            captured = inspect.getclosurevars(official_get_vla_action).nonlocals
            official_get_vla_action = captured.get("prediction")
        if official_get_vla_action is None or official_get_vla_action.__name__ != "get_vla_action":
            raise ValueError("Expected the official get_vla_action helper or its known restore wrapper")
        self._helper, helper_meta = _compile_adapted(official_get_vla_action, _Helper())
        predict, predict_meta = _compile_adapted(model.predict_action, _Prediction())
        regression, regression_meta = _compile_adapted(model._regression_or_discrete_prediction, _Regression())
        self.predict_action = types.MethodType(predict, self)
        self._regression_or_discrete_prediction = types.MethodType(regression, self)
        self.metadata = {
            "kind": "pinned_official_AST_continuous_regression_only",
            "helper": helper_meta, "predict_action": predict_meta, "regression": regression_meta,
            "gripper_binarization": False,
            "gradient_breaks_removed": ["inference_mode", "cpu.detach.numpy"],
            "model_and_source_files_mutated": False,
        }

    def __getattr__(self, name):
        return getattr(self.model, name)

    def predict(self, cfg, processor, observation, task_description, head, proprio):
        import torch
        if (head is None or hasattr(head, "noise_scheduler") or not cfg.use_l1_regression
                or cfg.use_diffusion or cfg.use_film or cfg.num_images_in_input != 2
                or not cfg.use_proprio or proprio is None):
            raise ValueError("Only the pinned two-image/proprio continuous regression path is supported")
        fresh = {key: observation[key].copy() for key in ("full_image", "wrist_image", "state")}
        result = self._helper(cfg, self, processor, fresh, task_description,
                              action_head=head, proprio_projector=proprio,
                              noisy_action_projector=None, use_film=False)
        if not isinstance(result, torch.Tensor) or tuple(result.shape) != (8, 7):
            raise RuntimeError("Continuous action path did not return an 8 by 7 tensor")
        if not bool(torch.isfinite(result).all()):
            raise FloatingPointError("Nonfinite continuous action prediction")
        return result

    def denormalize(self, normalized, key):
        """Torch equivalent of the official mixed float32/float64 NumPy expression.

        Preserve the float32 +1 and *0.5 before promotion to float64, exactly as
        NumPy evaluates the original routine.  No clipping or gripper threshold.
        """
        import torch
        stats = self.model.get_action_stats(key)
        namespace = self.model._unnormalize_actions.__func__.__globals__
        normalization = namespace["ACTION_PROPRIO_NORMALIZATION_TYPE"]
        kinds = namespace["NormalizationType"]
        if normalization == kinds.BOUNDS:
            low, high = stats["min"], stats["max"]
        elif normalization == kinds.BOUNDS_Q99:
            low, high = stats["q01"], stats["q99"]
        else:
            raise ValueError("Unsupported official normalization convention")
        low = torch.as_tensor(low, device=normalized.device, dtype=torch.float64)
        high = torch.as_tensor(high, device=normalized.device, dtype=torch.float64)
        mask = torch.as_tensor(stats.get("mask", [True] * 7), device=normalized.device, dtype=torch.bool)
        value = normalized.float()
        scaled = (0.5 * (value + 1)).double() * (high - low + 1e-8) + low
        return torch.where(mask, scaled, value.double())


def build_action_path(model, get_vla_action):
    return ContinuousActionPath(model, get_vla_action)
