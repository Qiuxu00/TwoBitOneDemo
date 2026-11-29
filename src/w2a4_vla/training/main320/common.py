"""Fresh rank-32 single-scale LoRA with true batches of four.

U/V and theta are trainable. Source records remain immutable; theta changes
the effective single-stage scale. W4 supplies output supervision only.
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_BASE = Path('outputs/main320/base')
DEFAULT_TEACHER = Path('artifacts/w4a4_teacher')
DEFAULT_ASSETS = Path('data/main320_assets.json')
EPOCHS = [10] * 3 + [6] * 26 + [10] * 3
RANK = 32
ALPHA = 16.
BATCH_SIZE = 4

from .. import runtime
PROJECTIONS = runtime.PROJECTIONS
from ..runtime import (read, write, digest, emit, save_training, load_training,
                       snapshot, load_records, parameters, forward_outputs,
                       advance, compare_outputs, records)


def setup(teacher_root=None):
    if teacher_root is not None:
        runtime.TEACHER = Path(teacher_root)
    return runtime.setup()


def quantizers():
    from ...quantization import core
    return core


def make_adapter(base_record, block_index=0, projection_index=0):
    if base_record['kind'] != 'single' or (base_record['w_bits'], base_record['a_bits']) != (2, 4):
        raise ValueError('This experiment requires the completed single-scale W2A4 base')
    module = quantizers().AdaptedLinear(base_record, grid=None,
        seed=7 + block_index * len(PROJECTIONS) + projection_index, rank=RANK, alpha=ALPHA)
    module.theta.requires_grad_(True)
    return module


def build_single_block(original, base_records, index=0, device='cuda'):
    import copy
    block = copy.deepcopy(original).cpu().eval().requires_grad_(False)
    for j, name in enumerate(PROJECTIONS):
        runtime.replace(block, name, make_adapter(base_records[name], index, j))
    return block.to(device)


def build_teacher_block(original, index, factory):
    block = factory.build_block(original, index).cuda().eval().requires_grad_(False)
    for name in PROJECTIONS:
        block.get_submodule(name).materialize_weight()
    return block


def assert_uv_theta(module):
    names = tuple(parameters(module))
    if not names or any(not n.endswith(('lowrank_U', 'lowrank_V', 'theta')) for n in names):
        raise RuntimeError(f'Only U/V and theta may be trained: {names}')
    return names


def assert_fixed_record(record, base_record, *, initial=False):
    import torch
    if record['kind'] != 'single' or 's4' in record or 'z4_packed' in record:
        raise AssertionError('A second quantization grid entered a single-scale experiment')
    for key in ('z2',) + (('scale', 'q2_packed') if initial else ()):
        if not torch.equal(record[key].cpu(), base_record[key].cpu()):
            raise AssertionError(f'Frozen base field changed: {key}')
    if record['scale'].shape != base_record['scale'].shape or not bool(
            torch.isfinite(record['scale']).all() and (record['scale'] > 0).all()):
        raise AssertionError('Invalid learned single-stage scale')


def restore(module, state):
    """Restore only this fresh rank-32 U/V/theta experiment's complete state."""
    named = parameters(module)
    if set(named) != set(state) or any(named[name].shape != value.shape
                                      for name, value in state.items()):
        raise ValueError('Training state does not match rank-32 U/V/theta tensors')
    runtime.restore(module, state)


def make_optimizer(named, lr=1e-4, theta_lr=1e-3):
    from ...quantization.lowrank_quantizer import FP32StateAdam
    uv = [p for n, p in named.items() if n.endswith(('lowrank_U', 'lowrank_V'))]
    theta = [p for n, p in named.items() if n.endswith('.theta')]
    if len(uv) != 2 * len(theta) or len(uv) + len(theta) != len(named):
        raise ValueError('Expected paired U/V and one theta per projection')
    return FP32StateAdam([dict(params=uv, lr=lr), dict(params=theta, lr=theta_lr)])


def restore_optimizer(optimizer, state):
    """Resume this experiment's two parameter groups without legacy migration."""
    if len(state['param_groups']) != 2:
        raise ValueError('Expected U/V and theta optimizer groups from this experiment')
    optimizer.load_state_dict(state)


def load_assets(path=DEFAULT_ASSETS):
    assets = read(path)
    train = assets['calibration_provenance']
    valid = assets['validation_provenance']
    if (len(train), len(valid)) != (320, 640):
        raise ValueError('Expected the W4 320-observation selection and unchanged 640 development observations')
    tasks = {}
    for row in train:
        tasks.setdefault((row['suite'], row['task_index']), []).append(row)
    if len(tasks) != 40 or any(len(rows) != 8 or len({r['trajectory_id'] for r in rows}) != 1
                               for rows in tasks.values()):
        raise ValueError('Training requires one trajectory and eight timestamps for each of 40 tasks')
    # This copy describes the student; the source W4 selection is left untouched.
    assets = dict(assets, weight_bits=2, activation_bits=4, train_count=320,
                  validation_count=640, epochs_by_block=EPOCHS)
    return assets
