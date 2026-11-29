"""Compare full B4 action gradients with and without nested row recomputation.

The selected block LoRA is loaded into a temporary model. No optimizer step or
formal weight write occurs. Real FP32 Adam moments remain allocated during both
passes so the memory check includes the steady-state optimizer storage.
"""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import time
import traceback

from . import common as c
from . import batching
from . import global_train as g


def compare_tensor(actual, expected, torch, *, rtol=1e-5, atol=1e-8):
    exact = bool(torch.equal(actual, expected))
    actual, expected = actual.double(), expected.double()
    error = (actual - expected).abs()
    return dict(exact=exact,
                allclose=exact or bool(torch.allclose(actual, expected, rtol=rtol, atol=atol)),
                max_absolute_error=float(error.max()),
                max_relative_error=float((error / expected.abs().clamp_min(atol)).max()))


def compare_values(actual, reference, torch):
    if actual['gradients'].keys() != reference['gradients'].keys():
        raise AssertionError('The two execution modes produced different gradient names')
    output = compare_tensor(actual['output'], reference['output'], torch)
    loss = compare_tensor(actual['loss'], reference['loss'], torch)
    gradients = {name: compare_tensor(value, reference['gradients'][name], torch)
                 for name, value in actual['gradients'].items()}
    checks = [output, loss, *gradients.values()]
    return dict(passed=all(item['allclose'] for item in checks),
                exact=all(item['exact'] for item in checks), rtol=1e-5, atol=1e-8,
                output=output, loss=loss, gradient_tensors=len(gradients), gradients=gradients)


def clear_gradients(named, torch):
    for parameter in named.values():
        parameter.grad = None
    gc.collect()
    torch.cuda.empty_cache()


def reserve_optimizer_moments(named, torch):
    """Allocate the exact existing optimizer's two FP32 states without updating."""
    optimizer = c.make_optimizer(named)
    for parameter in named.values():
        state = optimizer.state[parameter]
        state['step'] = 0
        state['exp_avg'] = torch.zeros_like(parameter, dtype=torch.float32)
        state['exp_avg_sq'] = torch.zeros_like(parameter, dtype=torch.float32)
    return optimizer


def full_batch_probe(layers, named, norm, head, action_path, initial, layouts,
                     keys, targets, old, torch, *, row_checkpoint):
    g.set_weight_row_checkpoint(layers, row_checkpoint)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    begin = time.perf_counter()
    actual = g.prediction_batch(layers, norm, head, action_path,
        initial['train'], layouts['train'], keys['train'], 'action', old, training=True)
    loss = g.mse_batch(actual, targets['train']['action'], 'action')
    if not bool(torch.isfinite(loss)):
        raise FloatingPointError('Nonfinite full-batch verification loss')
    loss.backward()
    torch.cuda.synchronize()
    seconds = time.perf_counter() - begin
    peak_allocated = torch.cuda.max_memory_allocated()
    peak_reserved = torch.cuda.max_memory_reserved()
    missing = [name for name, p in named.items() if p.grad is None]
    nonfinite = [name for name, p in named.items()
                 if p.grad is not None and not bool(torch.isfinite(p.grad).all())]
    if len(named) != 672 or missing or nonfinite:
        raise RuntimeError(f'Broken 32-block gradient path: count={len(named)}, '
                           f'missing={missing}, nonfinite={nonfinite}')
    if any(p.requires_grad or p.grad is not None
           for module in (norm, head) for p in module.parameters()):
        raise AssertionError('Frozen final norm or action head received parameter gradients')
    captured = dict(output=actual.detach().cpu().clone(), loss=loss.detach().cpu().clone(),
                    gradients={name: p.grad.detach().cpu().clone() for name, p in named.items()})
    grouped = {suffix: dict(
        tensors=sum(name.endswith(suffix) for name in named),
        nonzero_tensors=sum(bool(torch.count_nonzero(p.grad)) for name, p in named.items()
                            if name.endswith(suffix)))
        for suffix in ('lowrank_U', 'lowrank_V', 'theta')}
    report = dict(loss=float(loss.detach()), batch_size=len(initial['train']),
                  checkpoint_all_blocks=True, checkpoint_quantized_weight_rows=row_checkpoint,
                  forward_backward_seconds=seconds, peak_allocated_bytes=peak_allocated,
                  peak_reserved_bytes=peak_reserved, gradient_tensors=len(named),
                  all_gradients_present_finite=True, gradient_groups=grouped,
                  action_head_frozen=True, final_norm_frozen=True)
    return report, captured


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--assets', type=Path, default=c.DEFAULT_ASSETS)
    parser.add_argument('--base', type=Path, default=c.DEFAULT_BASE)
    parser.add_argument('--teacher', type=Path, default=c.DEFAULT_TEACHER)
    parser.add_argument('--block-run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    args.targets_cache = args.output / 'probe_teacher_targets.pt'
    args.branch = 'action'
    summary = dict(complete=False, diagnostic_only=True, optimizer_steps=0,
                   formal_weights_written=False, rank=c.RANK, alpha=c.ALPHA,
                   batch_size=c.BATCH_SIZE, execution_mode=g.execution_mode(),
                   assets=str(args.assets), assets_sha256=c.digest(args.assets),
                   base=str(args.base), block_run=str(args.block_run), teacher=str(args.teacher))
    try:
        torch, legacy, old, candidate = c.setup(args.teacher)
        assets = c.load_assets(args.assets)
        all_pairs = c.runtime.observations(assets, old)
        pairs = {'train': all_pairs['train'][:c.BATCH_SIZE],
                 'validation': all_pairs['validation'][:1]}
        if len(pairs['train']) != 4 or c.BATCH_SIZE != 4:
            raise ValueError('Verification requires one true four-observation batch')
        c.emit(args.output, 'capture_probe_observations')
        model, initial, layouts, resources = g.capture_inputs(
            assets, pairs, args.output, legacy, old, candidate)
        summary['attention'] = batching.install_attention(model)
        targets, keys, action_path = g.prepare_targets(
            args, assets, pairs, model, initial, layouts, resources, old, torch)
        layers, named, identity = g.build_student(args, model, torch)
        summary['identity'] = identity
        summary['observation_lengths'] = [old.hidden_input(row).shape[1]
                                          for row in initial['train']]
        summary['action_spans'] = layouts['train']
        norm = model.language_model.model.norm.cuda().eval().requires_grad_(False)
        head = resources['head'].cuda().eval().requires_grad_(False)
        resources.pop('proprio', None)
        resources.pop('processor', None)
        gc.collect()
        torch.cuda.empty_cache()
        optimizer = reserve_optimizer_moments(named, torch)
        summary['optimizer_moments_reserved'] = True
        summary['optimizer_moment_bytes'] = sum(
            value.numel() * value.element_size()
            for state in optimizer.state.values() for value in state.values()
            if isinstance(value, torch.Tensor))
        summary['gpu_name'] = torch.cuda.get_device_name()
        summary['gpu_total_bytes'] = torch.cuda.get_device_properties(0).total_memory
        cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state_all()
        c.emit(args.output, 'probe_without_row_recomputation')
        requested, requested_values = full_batch_probe(
            layers, named, norm, head, action_path, initial, layouts, keys, targets,
            old, torch, row_checkpoint=False)
        summary['requested_probe'] = requested
        c.write(args.output / 'requested_probe.json', requested)
        clear_gradients(named, torch)
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state_all(cuda_rng)
        c.emit(args.output, 'probe_original_nested_recomputation')
        reference, reference_values = full_batch_probe(
            layers, named, norm, head, action_path, initial, layouts, keys, targets,
            old, torch, row_checkpoint=True)
        summary['reference_probe'] = reference
        comparison = compare_values(requested_values, reference_values, torch)
        summary['equivalence'] = comparison
        summary['complete'] = comparison['passed']
        g.set_weight_row_checkpoint(layers, False)
        clear_gradients(named, torch)
        c.write(args.output / 'summary.json', summary)
        if not comparison['passed']:
            raise RuntimeError('Removing row recomputation changed full action output or gradients '
                               'beyond rtol=1e-5, atol=1e-8; training must not start')
        c.emit(args.output, 'verification_complete', complete=True,
               exact=comparison['exact'], peak_allocated_bytes=requested['peak_allocated_bytes'],
               optimizer_steps=0)
    except BaseException as exc:
        summary.update(complete=False, error=repr(exc), traceback=traceback.format_exc())
        c.write(args.output / 'summary.json', summary)
        raise


if __name__ == '__main__':
    main()
