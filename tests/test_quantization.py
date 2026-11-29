"""Numerical export, frozen-reference and gradient contracts; no VLA weights."""
import copy
import pytest
import torch
from torch import nn

from w2a4_vla.quantization import AdaptedLinear, ExportedLinear, LWCLinear, pack, unpack
from w2a4_vla.quantization.lowrank_quantizer import FP32StateAdam
from w2a4_vla.export import fold_projection, validate_record


def make_base():
    torch.manual_seed(7)
    return LWCLinear(nn.Linear(64, 8, bias=False, dtype=torch.bfloat16), row_chunk=4)


def test_w2_packing_roundtrip_with_padding():
    codes = torch.tensor([0, 1, 2, 3, 3, 2, 1, 0, 2], dtype=torch.uint8)
    assert torch.equal(codes, unpack(pack(codes), codes.numel()))


def test_clipping_gradients_and_exact_export():
    layer = make_base()
    x = torch.randn(2, 3, 64, dtype=torch.bfloat16)
    layer(x).float().square().mean().backward()
    assert [name for name, p in layer.named_parameters() if p.requires_grad] == ['clip_logits']
    assert torch.isfinite(layer.clip_logits.grad).all()
    assert torch.count_nonzero(layer.clip_logits.grad)
    assert layer.weight_source.grad is None
    with torch.no_grad():
        packed = fold_projection(layer)
        assert torch.equal(layer(x), ExportedLinear(packed)(x))


def test_inside_quantizer_lora_theta_and_branch_free_fold():
    base = make_base().export_record()
    original = copy.deepcopy(base)
    layer = AdaptedLinear(base, rank=32, alpha=16., seed=7, row_chunk=4)
    with torch.no_grad():
        layer.lowrank_U.normal_(0, 0.15)
        layer.theta.fill_(0.1)
    x = torch.randn(2, 4, 64, dtype=torch.bfloat16)
    layer(x).float().square().mean().backward()
    assert {n for n, p in layer.named_parameters() if p.requires_grad} == {'lowrank_U', 'lowrank_V', 'theta'}
    for parameter in (layer.lowrank_U, layer.lowrank_V, layer.theta):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert torch.count_nonzero(parameter.grad)
    for key in ('q2_packed', 'scale', 'z2'):
        assert torch.equal(base[key], original[key])
    with torch.no_grad():
        folded = fold_projection(layer)
        deployed = ExportedLinear(folded)
        assert torch.equal(layer(x), deployed(x))
        assert len(list(deployed.parameters())) == 0
        assert not {'lowrank_U', 'lowrank_V', 'theta'} & folded.keys()
        assert torch.equal(folded['z2'], base['z2'])


def test_frozen_head_preserves_student_gradient():
    from w2a4_vla.training.main320.global_train import mse_batch
    student = AdaptedLinear(make_base().export_record(), rank=32, alpha=16.)
    head = nn.Linear(8, 7, dtype=torch.bfloat16).requires_grad_(False)
    prediction = head(student(torch.randn(4, 8, 64, dtype=torch.bfloat16)))
    target = torch.zeros_like(prediction)
    loss = mse_batch(prediction, target, 'action')
    loss.backward()
    assert head.weight.grad is None
    assert student.lowrank_U.grad is not None
    assert torch.count_nonzero(student.lowrank_U.grad)


def test_fp32_moments_survive_optimizer_resume():
    p = nn.Parameter(torch.ones(4, dtype=torch.bfloat16))
    optimizer = FP32StateAdam([p])
    p.grad = torch.full_like(p, 0.125)
    optimizer.step()
    saved = copy.deepcopy(optimizer.state_dict())
    resumed = FP32StateAdam([nn.Parameter(p.detach().clone())])
    resumed.load_state_dict(saved)
    state = next(iter(resumed.state.values()))
    for key in ('exp_avg', 'exp_avg_sq'):
        assert state[key].dtype == torch.float32
        assert torch.equal(state[key], saved['state'][0][key])


def test_invalid_scale_rejected():
    record = make_base().export_record()
    record['scale'].zero_()
    with pytest.raises(ValueError, match='scale'):
        validate_record(record)
