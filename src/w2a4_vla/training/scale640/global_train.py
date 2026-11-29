"""Single-scale rank-32 LoRA final-action joint training with true batches of four.

Trainable tensors are BF16 U/V and FP32 theta. Source Q2/scale/zero are frozen;
effective single-stage scales change through theta.
Frozen vision/input computation is cached at decoder block zero; every update
still differentiates continuously through all 32 current student blocks.
"""
from __future__ import annotations

import argparse
import gc
import inspect
import json
from pathlib import Path
from types import MethodType
import sys
import time

from . import common as c
from . import batching as batch_ops
from .memory_tracking import MemoryTracker


def atomic_torch(path, value, torch):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def cpu_tree(value, torch):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_tree(item, torch) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(cpu_tree(item, torch) for item in value)
    return value


def append(path, row):
    with Path(path).open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(row, allow_nan=False) + '\n')


def capture_inputs(assets, pairs, root, legacy, old, candidate):
    """Keep the official action head and capture its exact action-token slice.

    The slice starts at NUM_PATCHES + NUM_PROMPT_TOKENS, not necessarily the
    last 56 positions. The official bound arguments are recorded per sample.
    """
    resources, spans = {}, []
    initialize = legacy.initialize_teacher

    def retain(*args, **kwargs):
        result = initialize(*args, **kwargs)
        cfg, model, head, proprio, processor, predict, metadata = result
        resources.update(cfg=cfg, model=model, head=head, predict=predict,
                         proprio=proprio, processor=processor, metadata=metadata)
        original = model._regression_or_discrete_prediction
        signature = inspect.signature(original)

        def tracked(*positional, **keyword):
            bound = signature.bind(*positional, **keyword).arguments
            start = int(bound['NUM_PATCHES']) + int(bound['NUM_PROMPT_TOKENS'])
            spans.append((start, start + 56))
            return original(*positional, **keyword)

        model._regression_or_discrete_prediction = tracked
        resources['restore_regression'] = original
        return result

    legacy.initialize_teacher = retain
    try:
        model, initial = candidate.capture(assets, pairs, root, legacy, old)
    finally:
        legacy.initialize_teacher = initialize
        if 'model' in resources:
            resources['model']._regression_or_discrete_prediction = resources.pop('restore_regression')
    if len(spans) != sum(map(len, pairs.values())):
        raise RuntimeError('Official action slice was not captured once per observation')
    layouts, offset = {}, 0
    for split, observations in pairs.items():
        layouts[split] = spans[offset:offset + len(observations)]
        offset += len(observations)
        for record, (start, end) in zip(initial[split], layouts[split]):
            if not 0 <= start < end <= old.hidden_input(record).shape[1] or end - start != 56:
                raise RuntimeError('Invalid official action-token span')
    c.write(root / 'action_slices.json', layouts)
    return model, initial, layouts, resources


def load_action_path(model, predict):
    # The same differentiable final-action adapter used by the earlier plan.
    from .joint_action_path import build_action_path
    return build_action_path(model, predict)


def action_features(hidden, norm, span):
    start, end = span
    result = norm(hidden)[:, start:end, :]
    if result.shape[1:] != (56, 4096):
        raise RuntimeError(f'Expected official action features [B,56,4096], got {result.shape}')
    return result


def continuous_actions(features, head, action_path, key):
    normalized = head.predict_action(features).reshape(8, 7).float()
    return action_path.denormalize(normalized, key)


def prepare_targets(args, assets, pairs, model, initial, layouts, resources, old, torch):
    factory = c.runtime.teacher_factory()
    identity = dict(assets_sha256=c.digest(args.assets), teacher=factory.identity,
                    action_slices={key: [list(span) for span in value] for key, value in layouts.items()},
                    target='W4A4_final_norm_action_features_and_official_continuous_actions',
                    gripper_binarized=False, demonstration_action_supervision=False)
    cache = args.targets_cache or args.block_run / 'global_teacher_targets.pt'
    action_path = load_action_path(model, resources['predict'])
    keys = {split: [old.prediction_config(resources['cfg'], model.norm_stats, row).unnorm_key
                    for _, row in observations] for split, observations in pairs.items()}
    norm, head = model.language_model.model.norm, resources['head']
    if cache.exists():
        payload = torch.load(cache, map_location='cpu', weights_only=True)
        if payload['identity'] != identity or payload['keys'] != keys:
            raise RuntimeError('Shared teacher targets belong to another model/data/action layout')
        c.emit(args.output, 'teacher_cache_loaded', path=str(cache))
        return payload['targets'], keys, action_path

    factory.verify_original(model.language_model.model.layers)
    teacher_inputs = {key: list(value) for key, value in initial.items()}
    for index, original in enumerate(model.language_model.model.layers):
        teacher = c.build_teacher_block(original, index, factory)
        outputs = {split: c.forward_outputs(teacher, records, old)
                   for split, records in teacher_inputs.items()}
        teacher_inputs = {split: c.advance(teacher_inputs[split], values, old)
                          for split, values in outputs.items()}
        del teacher, outputs
        torch.cuda.empty_cache()
        c.emit(args.output, 'teacher_prefix_cached', block=index + 1)
    norm.cuda().eval().requires_grad_(False)
    head.cuda().eval().requires_grad_(False)
    targets = {}
    with torch.no_grad():
        for split, records in teacher_inputs.items():
            features, actions = [], []
            for record, span, key in zip(records, layouts[split], keys[split]):
                hidden = old.hidden_input(record).cuda()
                feature = action_features(hidden, norm, span)
                action = continuous_actions(feature, head, action_path, key)
                features.append(feature.cpu().clone())
                actions.append(action.cpu().clone())
            targets[split] = dict(feature=features, action=actions)
    del teacher_inputs
    norm.cpu()
    head.cpu()
    torch.cuda.empty_cache()
    atomic_torch(cache, dict(identity=identity, keys=keys, targets=targets,
                            action_path=action_path.metadata), torch)
    c.emit(args.output, 'teacher_cache_saved', path=str(cache), bytes=cache.stat().st_size)
    return targets, keys, action_path


def execution_mode():
    return dict(checkpoint_all_blocks=True, checkpoint_quantized_weight_rows=False)


def weight_without_row_checkpoint(module):
    """Keep each row operation unchanged; reuse its graph within block backward."""
    import torch
    values = []
    for start in range(0, module.out_features, module.row_chunk):
        end = min(start + module.row_chunk, module.out_features)
        values.append(module._rows(start, end, module.lowrank_U[start:end],
                                   module.lowrank_V, module.theta[start:end]))
    return torch.cat(values)


def set_weight_row_checkpoint(layers, enabled):
    """Probe-only switch between the original class method and the new wrapper."""
    for block in layers:
        for name in c.PROJECTIONS:
            module = block.get_submodule(name)
            if module._decoded_weight is not None:
                raise RuntimeError('Cannot change training recomputation with a cached weight')
            if enabled:
                module.__dict__.pop('quantized_weight', None)
            else:
                module.quantized_weight = MethodType(weight_without_row_checkpoint, module)


def build_student(args, model, torch):
    """Start every branch at clean selected U/V over immutable source W2."""
    c.validate_stage_source(args.base, args.assets)
    c.validate_stage_source(args.block_run, args.assets)
    layers = model.language_model.model.layers
    base_hashes, clean_hashes = {}, {}
    for index, block in enumerate(layers):
        base = c.load_records(args.base, index)
        path = args.block_run / 'blocks' / f'{index:02d}' / 'training.pt.gz'
        state = c.load_training(path)
        if Path(state['base']).resolve() != args.base.resolve():
            raise RuntimeError('Clean block U/V refers to a different source W2 base')
        block.eval().requires_grad_(False)
        for j, name in enumerate(c.PROJECTIONS):
            c.runtime.replace(block, name, c.make_adapter(base[name], index, j))
        c.restore(block, state['selected'])
        c.assert_uv_theta(block)
        base_hashes[str(index)] = c.digest(args.base / 'blocks' / f'{index:02d}' / 'packed.pt')
        clean_hashes[str(index)] = c.digest(path)
    set_weight_row_checkpoint(layers, False)
    layers.cuda()
    named = c.parameters(layers)
    if len(layers) != 32 or len(named) != 32 * 7 * 3:
        raise RuntimeError('Joint training requires 448 U/V tensors plus 224 theta tensors')
    if any(p.dtype != (torch.float32 if n.endswith('.theta') else torch.bfloat16)
           for n, p in named.items()):
        raise RuntimeError('U/V must be BF16 and theta must be FP32')
    return layers, named, dict(source_base_blocks=base_hashes, clean_block_training=clean_hashes)


def forward_full(layers, record, old, *, checkpointed):
    """Move only the immutable input; never detach between decoder blocks."""
    from torch.utils.checkpoint import checkpoint
    args, kwargs, _ = record
    device = next(layers.parameters()).device
    args = old.move_tree(tuple(args), device)
    kwargs = old.move_tree(dict(kwargs), device)
    if args:
        hidden, rest = args[0], args[1:]
    else:
        hidden, rest = kwargs.pop('hidden_states'), ()
    kwargs['use_cache'] = False
    for block in layers:
        def apply(value, current=block):
            return old.hidden_output(current(value, *rest, **kwargs))
        hidden = checkpoint(apply, hidden, use_reentrant=False) if checkpointed else apply(hidden)
    return hidden


def prediction(layers, norm, head, action_path, record, span, key, branch, old, *, training):
    hidden = forward_full(layers, record, old, checkpointed=training)
    features = action_features(hidden, norm, span)
    return features if branch == 'feature' else continuous_actions(features, head, action_path, key)



def prediction_batch(layers, norm, head, action_path, records, spans, keys, branch, old, *, training):
    """One batched 32-block graph and one batched frozen action-head call."""
    from torch.utils.checkpoint import checkpoint
    import torch
    device = next(layers.parameters()).device
    batch = batch_ops.collate_records(records, old, device)
    hidden = batch['hidden']
    for block in layers:
        def apply(value, current=block):
            return batch_ops.apply_block(current, value, batch, old)
        hidden = checkpoint(apply, hidden, use_reentrant=False) if training else apply(hidden)
    features = batch_ops.action_features_batch(hidden, norm, spans)
    if features.shape != (len(records), 56, 4096):
        raise RuntimeError(f'Invalid batched official action features: {features.shape}')
    if branch == 'feature':
        return features
    normalized = head.predict_action(features).reshape(len(records), 8, 7).float()
    return torch.stack([action_path.denormalize(normalized[index], key)
                        for index, key in enumerate(keys)])


def mse_batch(actual, expected, branch):
    """Every observation contributes the same weight to one optimizer update."""
    import torch
    return torch.stack([mse(actual[index:index + 1] if branch == 'feature' else actual[index],
                            target, branch) for index, target in enumerate(expected)]).mean()


def mse(actual, expected, branch):
    expected = expected.to(actual.device)
    # Official final actions are FP64 after their mixed-precision unnormalization.
    # Feature reconstruction explicitly accumulates its MSE in FP32.
    if branch == 'feature':
        actual, expected = actual.float(), expected.float()
    return (actual - expected).square().mean()


def score(args, layers, norm, head, action_path, initial, layouts, keys, targets, old, torch,
          *, return_predictions=False):
    """Evaluate one fixed student block at a time without rebuilding weights per sample.

    Only the current block's seven BF16 matrices are cached. Replacing CPU
    records in place bounds the extra hidden-state storage to one data split.
    Training never uses this detached path or its temporary weight cache.
    """
    values, predictions = [], []
    device = next(layers.parameters()).device
    records = [(tuple(positional), dict(keyword, use_cache=False), mask)
               for positional, keyword, mask in initial['validation']]
    with torch.no_grad():
        for block in layers:
            projections = [block.get_submodule(name) for name in c.PROJECTIONS]
            try:
                for module in projections:
                    module.materialize_weight()
                for index, record in enumerate(records):
                    hidden = old.block_forward(block, record, device)
                    records[index] = old.advance_input(record, hidden)
            finally:
                for module in projections:
                    module.release_weight()
        for record, span, key, expected in zip(records, layouts['validation'],
                                              keys['validation'], targets['validation'][args.branch]):
            features = action_features(old.hidden_input(record).to(device), norm, span)
            actual = features if args.branch == 'feature' else continuous_actions(features, head, action_path, key)
            value = mse(actual, expected, args.branch)
            if not bool(torch.isfinite(value)):
                raise FloatingPointError('Nonfinite development MSE')
            values.append(float(value))
            if return_predictions:
                predictions.append(actual.detach().cpu().clone())
    mean = sum(values) / len(values)
    return (mean, predictions) if return_predictions else mean


def trim_log(path, updates):
    if not path.exists():
        return
    rows = []
    for line in path.read_text().splitlines():
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            break
        if value['update'] <= updates:
            rows.append(value)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(''.join(json.dumps(row, allow_nan=False) + '\n' for row in rows))
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--assets', type=Path, default=c.DEFAULT_ASSETS)
    parser.add_argument('--base', type=Path, default=c.DEFAULT_BASE)
    parser.add_argument('--teacher', type=Path, default=c.DEFAULT_TEACHER)
    parser.add_argument('--block-run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--branch', choices=('feature', 'action'), required=True)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=c.BATCH_SIZE)
    parser.add_argument('--targets-cache', type=Path)
    parser.add_argument('--execution-verification', type=Path, required=True)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--theta-lr', type=float, default=1e-3)
    parser.add_argument('--save-every', type=int, default=20)
    args = parser.parse_args()
    if args.epochs != 5 or args.branch != 'action':
        raise ValueError('This experiment requires five epochs of original action MSE')
    if args.batch_size != c.BATCH_SIZE:
        raise ValueError('This experiment requires a true training batch of four observations')
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / 'summary.json').exists() and c.read(args.output / 'summary.json').get('complete'):
        print(json.dumps(dict(event='already_complete', output=str(args.output))), flush=True)
        return
    verification = c.read(args.execution_verification)
    if not (verification.get('complete') and verification.get('equivalence', {}).get('passed')
            and verification.get('execution_mode') == execution_mode()
            and verification.get('batch_size') == args.batch_size
            and verification.get('rank') == c.RANK and verification.get('alpha') == c.ALPHA
            and verification.get('optimizer_moments_reserved')):
        raise RuntimeError('A successful full-batch execution verification is required')
    if (verification.get('assets_sha256') != c.digest(args.assets)
            or Path(verification['base']).resolve() != args.base.resolve()
            or Path(verification['block_run']).resolve() != args.block_run.resolve()
            or Path(verification['teacher']).resolve() != args.teacher.resolve()):
        raise RuntimeError('Execution verification belongs to another model or data selection')
    torch, legacy, old, candidate = c.setup(args.teacher)
    memory = MemoryTracker(args.output, torch_module=torch, metadata={'stage': 'global_action', 'batch_size': 4})
    from ...quantization.lowrank_quantizer import FP32StateAdam
    assets = c.load_assets(args.assets)
    pairs = c.runtime.observations(assets, old)
    protocol = dict(format='single_scale_640_uv_theta_rank32_batch4_joint_v2', branch=args.branch, epochs=args.epochs,
                    assets=str(args.assets), assets_sha256=c.digest(args.assets), base=str(args.base),
                    block_run=str(args.block_run), teacher=str(args.teacher), train_count=640,
                    validation_count=640, trainable='U_V_theta', rank=c.RANK, alpha=c.ALPHA,
                    batch_size=args.batch_size, gradient_accumulation=False,
                    batch_loss_reduction='mean_of_per_observation_MSE',
                    source_q2_scale_zero_frozen=True, theta_frozen_zero=False,
                    effective_scales_learned=True, theta_learning_rate=args.theta_lr,
                    theta_optimizer_eps=1e-8, theta_storage='float32',
                    quantization='single_W2_to_BF16', activation_bits=4,
                    teacher_kind='w4a4', learning_rate=args.lr,
                    loss=('final_norm_actual_action_head_input_56x4096_MSE' if args.branch == 'feature'
                          else 'official_unnormalized_continuous_8x7_model_output_MSE'),
                    action_head_frozen=True, demonstration_action_supervision=False,
                    gripper_binarization_in_loss=False, all_32_blocks_continuous_backward=True,
                    **execution_mode(), execution_verification_sha256=c.digest(args.execution_verification),
                    selected_by='development_MSE_including_epoch0')
    if (args.output / 'configuration.json').exists():
        prior = c.read(args.output / 'configuration.json')
        if prior != protocol:
            raise RuntimeError('Joint resume configuration differs')
    c.write(args.output / 'configuration.json', protocol)
    c.write(args.output / 'provenance.json', {key: [row for _, row in value] for key, value in pairs.items()})
    c.emit(args.output, 'capture_inputs', branch=args.branch)
    with memory.scope('model_setup'):
        model, initial, layouts, resources = capture_inputs(assets, pairs, args.output, legacy, old, candidate)
        c.write(args.output / 'batching.json', batch_ops.install_attention(model))
    with memory.scope('teacher_targets'):
        targets, keys, action_path = prepare_targets(args, assets, pairs, model, initial, layouts,
                                                    resources, old, torch)
    with memory.scope('student_setup'):
        layers, named, identity = build_student(args, model, torch)
        if verification.get('identity') != identity:
            raise RuntimeError('Source base or selected block LoRA changed after execution verification')
        norm = model.language_model.model.norm.cuda().eval().requires_grad_(False)
        head = resources['head'].cuda().eval().requires_grad_(False)
        # Frozen vision/proprio/embedding work has already been captured; it cannot
        # depend on U/V. Only the evolving decoder path is recomputed each update.
        del pairs
        resources.pop('proprio', None)
        resources.pop('processor', None)
        gc.collect()
        torch.cuda.empty_cache()
        if (args.output / 'identity.json').exists() and c.read(args.output / 'identity.json') != identity:
            raise RuntimeError('Source W2 or clean block state changed during branch resume')
        c.write(args.output / 'identity.json', identity)
        c.write(args.output / 'action_path.json', action_path.metadata)
        optimizer = c.make_optimizer(named, args.lr, args.theta_lr)
    checkpoint_path = args.output / 'training.pt.gz'
    history, updates, epoch, sample = [], 0, 1, 0
    best, best_mse, best_epoch = None, float('inf'), 0
    epoch_sum, epoch_count = 0., 0

    def save_state():
        with memory.scope('checkpoint_save', epoch=epoch, update=updates):
            c.save_training(checkpoint_path, dict(format=protocol['format'], branch=args.branch,
                base=str(args.base), block_run=str(args.block_run), identity=identity,
                current=c.snapshot(layers), selected=best, selected_epoch=best_epoch,
                selected_validation_mse=best_mse, optimizer=cpu_tree(optimizer.state_dict(), torch),
                epoch=epoch, sample=sample, updates=updates, epoch_sum=epoch_sum, epoch_count=epoch_count,
                history=history, torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all()))

    if checkpoint_path.exists():
        state = c.load_training(checkpoint_path)
        if state['identity'] != identity or state['branch'] != args.branch:
            raise RuntimeError('Joint checkpoint has another branch or initialization')
        c.restore(layers, state['current'])
        c.restore_optimizer(optimizer, state['optimizer'])
        best, best_mse, best_epoch = state['selected'], state['selected_validation_mse'], state['selected_epoch']
        history, updates = state['history'], state['updates']
        epoch, sample = state['epoch'], state['sample']
        epoch_sum, epoch_count = state['epoch_sum'], state['epoch_count']
        torch.set_rng_state(state['torch_rng'])
        torch.cuda.set_rng_state_all(state['cuda_rng'])
        trim_log(args.output / 'updates.jsonl', updates)
        c.emit(args.output, 'resumed', epoch=epoch, sample=sample, updates=updates)
    else:
        with memory.scope('development', epoch=0):
            best_mse = score(args, layers, norm, head, action_path, initial, layouts, keys, targets, old, torch)
            best = c.snapshot(layers)
            history.append(dict(epoch=0, development_mse=best_mse, training_mse=None))
        save_state()
    c.write(args.output / 'epochs.json', history)
    global_memory_mark = memory.mark()
    started = time.time()
    while epoch <= args.epochs:
        for index in range(sample, len(initial['train']), args.batch_size):
            with memory.scope('train_update', epoch=epoch, update=updates + 1, batch_size=args.batch_size):
                torch.cuda.synchronize()
                begin = time.perf_counter()
                optimizer.zero_grad(set_to_none=True)
                stop = min(index + args.batch_size, len(initial['train']))
                actual = prediction_batch(layers, norm, head, action_path, initial['train'][index:stop],
                    layouts['train'][index:stop], keys['train'][index:stop], args.branch, old, training=True)
                loss = mse_batch(actual, targets['train'][args.branch][index:stop], args.branch)
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError('Nonfinite joint training loss')
                loss.backward()
                missing = [name for name, value in named.items() if value.grad is None]
                if missing:
                    raise RuntimeError(f'Broken joint backward path: {missing}')
                gradient = torch.nn.utils.clip_grad_norm_(list(named.values()), 1., error_if_nonfinite=True)
                optimizer.step()
                torch.cuda.synchronize()
                value = float(loss.detach())
                updates += 1
                sample = stop
                epoch_sum += value * (stop - index)
                epoch_count += stop - index
                row = dict(epoch=epoch, sample=sample, update=updates, loss=value,
                           batch_size=stop-index, gradient_accumulation=False,
                           gradient_norm=float(gradient), seconds=time.perf_counter() - begin,
                           memory_peak_scope='train_update',
                           peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                           peak_reserved_bytes=torch.cuda.max_memory_reserved())
                append(args.output / 'updates.jsonl', row)
                if updates <= 3 or updates % 20 == 0:
                    c.emit(args.output, 'update', branch=args.branch, **row)
                del actual, loss
            if updates % args.save_every == 0:
                save_state()
        with memory.scope('development', epoch=epoch):
            development = score(args, layers, norm, head, action_path, initial, layouts, keys, targets, old, torch)
            row = dict(epoch=epoch, training_mse=epoch_sum / epoch_count, development_mse=development,
                       updates=updates)
            history.append(row)
            if development < best_mse:
                best, best_mse, best_epoch = c.snapshot(layers), development, epoch
        c.write(args.output / 'epochs.json', history)
        c.emit(args.output, 'epoch_complete', branch=args.branch, selected_epoch=best_epoch, **row)
        epoch += 1
        sample, epoch_sum, epoch_count = 0, 0., 0
        save_state()

    if updates != 800:
        raise RuntimeError('The completed global phase must contain exactly 800 updates')
    with memory.scope('export'):
        c.restore(layers, best)
        quantizers = c.quantizers()
        blocks = []
        with torch.no_grad():
            for index, block in enumerate(layers):
                directory = args.output / 'blocks' / f'{index:02d}'
                directory.mkdir(parents=True, exist_ok=True)
                base = c.load_records(args.base, index)
                records = {}
                for name in c.PROJECTIONS:
                    module = block.get_submodule(name)
                    record = module.export_record()
                    c.assert_fixed_record(record, base[name])
                    quantizers.verify_export(module, record)
                    records[name] = record
                packed = directory / 'packed.pt'
                atomic_torch(packed, dict(format='nested_block_v1', block=index, projections=records), torch)
                report = dict(block=index + 1, branch=args.branch, selected_epoch=best_epoch,
                              selected_validation_mse=best_mse, trainable='U_V_theta',
                              source_scale_zero_unchanged=True, effective_scales_learned=True, export_exact=True,
                              packed_sha256=c.digest(packed), packed_bytes=packed.stat().st_size)
                c.write(directory / 'report.json', report)
                c.write(directory / 'complete.json', dict(complete=True, block=index,
                        packed_sha256=report['packed_sha256'], branch=args.branch,
                        selected_epoch=best_epoch, export_exact=True))
                blocks.append(report)
                c.emit(args.output, 'block_exported', block=index + 1, branch=args.branch)
    summary = dict(complete=True, branch=args.branch, epochs=args.epochs, updates=updates,
                   rank=c.RANK, alpha=c.ALPHA, batch_size=args.batch_size, gradient_accumulation=False,
                   selected_epoch=best_epoch, selected_validation_mse=best_mse,
                   base=str(args.base), block_run=str(args.block_run), blocks=blocks,
                   train_count=640, validation_count=640, trainable='U_V_theta',
                   quantization='single_W2_to_BF16', all_32_blocks_continuous_backward=True,
                   **execution_mode(), execution_verification_sha256=c.digest(args.execution_verification),
                   training_seconds_this_process=time.time() - started,
                   peak_allocated_bytes=memory.peaks(since=global_memory_mark)['peak_allocated_bytes'],
                   peak_reserved_bytes=memory.peaks(since=global_memory_mark)['peak_reserved_bytes'],
                   legacy_peak_scope='train_development_checkpoint_export_after_epoch0',
                   pure_training_memory=memory.peaks(scopes=('train_update',), since=global_memory_mark),
                   model_id=assets['model_id'], model_revision=assets['model_revision'])
    memory.close()
    c.write(args.output / 'summary.json', summary)
    c.emit(args.output, 'complete', branch=args.branch, updates=updates, selected_epoch=best_epoch)


if __name__ == '__main__':
    main()
