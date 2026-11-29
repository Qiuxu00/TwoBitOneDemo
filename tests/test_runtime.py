import importlib.util
import types
import pytest

from w2a4_vla.evaluation.runner import validate_plan
from w2a4_vla.runtime.checks import observation_normalization


def test_suite_normalization_cannot_leak_between_tasks():
    stats = {suite: {"action": {}, "proprio": {}} for suite in ("libero_spatial", "libero_goal")}
    assert observation_normalization(stats, {"suite": "libero_goal"}) == ("libero_goal", "libero_goal")
    with pytest.raises(ValueError):
        observation_normalization(stats, {"suite": "libero_goal", "normalization_key": "libero_spatial"})


def test_evaluation_plan_rejects_duplicate_episodes():
    row = {"suite": "libero_spatial", "task_id": 0, "initial_state_index": 0, "max_steps": 220}
    assert validate_plan([row]) == [row]
    with pytest.raises(ValueError, match="Duplicate"):
        validate_plan([row, row])


def test_prediction_does_not_mutate_original_observation():
    np = pytest.importorskip("numpy")
    from w2a4_vla.evaluation.policy import predict_observation
    cfg = types.SimpleNamespace(task_suite_name="libero_spatial", unnorm_key="libero_spatial")
    model = types.SimpleNamespace(norm_stats={"libero_goal": {"action": {}, "proprio": {}}})
    observation = {"full_image": np.zeros((2, 2, 3), dtype=np.uint8),
                   "wrist_image": np.zeros((2, 2, 3), dtype=np.uint8), "state": np.ones(8)}
    def predict(local_cfg, model, processor, obs, description, **kwargs):
        assert local_cfg.unnorm_key == "libero_goal"
        obs["state"][:] = 0
        return np.zeros((8, 7))
    context = (cfg, model, None, None, None, predict, {})
    assert predict_observation(context, observation, "libero_goal", "task").shape == (8, 7)
    assert np.array_equal(observation["state"], np.ones(8))
    assert cfg.unnorm_key == "libero_spatial"


def cuda_runtime():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or importlib.util.find_spec("triton") is None:
        pytest.skip("CUDA and Triton required")
    from w2a4_vla.runtime import configure_deterministic_runtime
    configure_deterministic_runtime()
    return torch


@pytest.mark.cuda
def test_real_fused_a4_and_w2_decode_equal_reference():
    torch = cuda_runtime()
    from w2a4_vla.quantization import LWCLinear, ExportedLinear, activation
    from w2a4_vla.runtime.activation import fused_qdq
    from w2a4_vla.runtime.matmul import decode_weight_one_kernel
    torch.manual_seed(7)
    source = torch.nn.Linear(128, 64, bias=False, device="cuda", dtype=torch.bfloat16)
    module = ExportedLinear(LWCLinear(source).export_record()).cuda()
    with torch.inference_mode():
        x = torch.randn(2, 8, 128, device="cuda", dtype=torch.bfloat16)
        assert torch.equal(fused_qdq(x), activation(x))
        assert torch.equal(decode_weight_one_kernel(module), module.decode_weight())


@pytest.mark.cuda
def test_real_workspace_controller_restores_forward():
    torch = cuda_runtime()
    from w2a4_vla.quantization import LWCLinear, ExportedLinear
    from w2a4_vla.runtime.backend import Controller, PROJECTIONS
    torch.manual_seed(7)
    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = torch.nn.Module()
            self.mlp = torch.nn.Module()
            for name in PROJECTIONS:
                parent, leaf = name.rsplit(".", 1)
                source = torch.nn.Linear(64, 64, bias=False, device="cuda", dtype=torch.bfloat16)
                setattr(getattr(self, parent), leaf, ExportedLinear(LWCLinear(source).export_record()).cuda())
        def forward(self, x):
            return sum(self.get_submodule(name)(x) for name in PROJECTIONS)
    block = Block().eval()
    model = types.SimpleNamespace(language_model=types.SimpleNamespace(model=types.SimpleNamespace(layers=[block])))
    with torch.inference_mode():
        x = torch.randn(1, 3, 64, device="cuda", dtype=torch.bfloat16)
        baseline = block(x)
        controller = Controller(model, "fused_reuse_workspace")
        try:
            assert torch.equal(block(x), baseline)
            assert controller.workspace_bytes == 64 * 64 * 2
            assert all(not state["active"] and not state["values"] for state in controller.states)
        finally:
            controller.close()
        assert torch.equal(block(x), baseline)


@pytest.mark.cuda
def test_optimizer_explicit_vision_capture_and_duplicate_guard():
    torch = cuda_runtime()
    from w2a4_vla.quantization import LWCLinear, ExportedLinear
    from w2a4_vla.runtime.backend import PROJECTIONS
    from w2a4_vla.runtime import install
    model = torch.nn.Module()
    model.language_model = torch.nn.Module()
    model.language_model.model = torch.nn.Module()
    block = torch.nn.Module()
    block.self_attn = torch.nn.Module()
    block.mlp = torch.nn.Module()
    for name in PROJECTIONS:
        parent, leaf = name.rsplit(".", 1)
        source = torch.nn.Linear(64, 64, bias=False, device="cuda", dtype=torch.bfloat16)
        setattr(block.get_submodule(parent), leaf, ExportedLinear(LWCLinear(source).export_record()).cuda())
    model.language_model.model.layers = torch.nn.ModuleList([block])
    model.vision_backbone = torch.nn.Linear(64, 64, device="cuda", dtype=torch.bfloat16)
    model.eval()
    with torch.inference_mode():
        x = torch.randn(1, 64, device="cuda", dtype=torch.bfloat16)
        expected = model.vision_backbone(x)
        controller = install(model, weight_mode="packed", vision_graph=True)
        try:
            with pytest.raises(RuntimeError, match="already installed"):
                install(model)
            assert torch.equal(model.vision_backbone(x), expected)
            assert controller.stats()["graph"]["capture_count"] == 0
            with controller.preparing():
                assert torch.equal(model.vision_backbone(x), expected)
            assert controller.stats()["graph"]["capture_count"] == 1
            assert torch.equal(model.vision_backbone(x), expected)
            assert torch.equal(model.vision_backbone(x), expected)
            assert controller.stats()["graph"]["capture_count"] == 1
        finally:
            controller.close()
        assert torch.equal(model.vision_backbone(x), expected)
