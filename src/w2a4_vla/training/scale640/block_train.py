"""Fresh single-scale rank-32 LoRA: true batches, U/V/theta from update one."""
from pathlib import Path
import argparse
import gc
import json
import time

from . import common as c
from . import batching
from .memory_tracking import MemoryTracker


def _materialize(block):
    import torch
    with torch.no_grad():
        for name in c.PROJECTIONS:
            block.get_submodule(name).materialize_weight()


def _release(block):
    for name in c.PROJECTIONS:
        block.get_submodule(name).release_weight()


def _trim_updates(path, last_update):
    if path.exists():
        rows = [line for line in path.read_text().splitlines()
                if json.loads(line)['update'] <= last_update]
        path.write_text(''.join(line + '\n' for line in rows))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--assets', type=Path, default=c.DEFAULT_ASSETS)
    parser.add_argument('--base', type=Path, default=c.DEFAULT_BASE)
    parser.add_argument('--teacher', type=Path, default=c.DEFAULT_TEACHER)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--learning-rate', type=float, default=1e-4)
    parser.add_argument('--theta-learning-rate', type=float, default=1e-3)
    parser.add_argument('--max-blocks', type=int, default=32)
    parser.add_argument('--batch-size', type=int, default=c.BATCH_SIZE)
    args = parser.parse_args()
    if args.batch_size != c.BATCH_SIZE:
        raise ValueError('This experiment requires true batch size four')
    torch, legacy, old, candidate = c.setup(args.teacher)
    q = c.quantizers()
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    memory = MemoryTracker(root, torch_module=torch, metadata={'stage': 'block_only', 'batch_size': 4})
    assets = c.load_assets(args.assets)
    c.validate_stage_source(args.base, args.assets)
    protocol = dict(stage='single', teacher_kind='w4a4', trainable='U_V_theta',
        base_source_codes_frozen=True, base_scales_frozen=True, base_zero_points_frozen=True,
        theta_frozen=False, effective_scales_learned=True, lowrank_inside_weight_quantization=True,
        no_lora_inference_branch=True, rank=c.RANK, alpha=c.ALPHA, batch_size=args.batch_size,
        true_batched_forward=True, gradient_accumulation_steps=1,
        loss_reduction='mean_of_per_observation_valid_position_mse', lowrank_storage='bfloat16',
        optimizer_moments='float32', fp32_master_parameters=False,
        seed=7, epochs_by_block=c.EPOCHS, train_count=640, validation_count=640,
        optimizer_updates_per_epoch=160, expected_total_updates=160 * sum(c.EPOCHS[:args.max_blocks]),
        learning_rate=args.learning_rate, theta_learning_rate=args.theta_learning_rate,
        theta_optimizer_eps=1e-8, theta_storage='float32',
        initialization='fresh_U_zero_V_seeded_theta_zero', prior_uv_only_history=None,
        trainable_from_first_update='U_V_theta', base=str(args.base), teacher=str(args.teacher),
        assets=str(args.assets), assets_sha256=c.digest(args.assets),
        base_summary_sha256=c.digest(args.base / 'summary.json'),
        teacher_manifest_sha256=c.digest(args.teacher / 'manifest.json'),
        loss='complete_block_valid_position_mse', student_prefix='own_selected_exported_prefix',
        teacher_prefix='own_fixed_w4_prefix', max_blocks=args.max_blocks,
        source_sha256={p.name: c.digest(p) for p in c.HERE.glob('*.py')})
    if (root / 'configuration.json').exists():
        previous = c.read(root / 'configuration.json')
        for key in ('stage', 'seed', 'epochs_by_block', 'learning_rate',
                    'theta_learning_rate', 'rank', 'alpha', 'batch_size', 'trainable',
                    'initialization', 'assets_sha256', 'base_summary_sha256',
                    'teacher_manifest_sha256'):
            if previous[key] != protocol[key]:
                raise ValueError(f'Resume configuration changed: {key}')
    c.write(root / 'configuration.json', protocol)
    c.write(root / 'assets.json', assets)
    with memory.scope('model_setup'):
        obs = c.runtime.observations(assets, old)
        c.write(root / 'provenance.json', {k: [r for _, r in v] for k, v in obs.items()})
        c.emit(root, 'capture_inputs', train_count=640, validation_count=640)
        model, initial = candidate.capture(assets, obs, root, legacy, old)
        batching.install_attention(model)
        layers = model.language_model.model.layers
        teacher_inputs = {k: list(v) for k, v in initial.items()}
        student_inputs = {k: list(v) for k, v in initial.items()}
        del initial, obs
        factory = c.runtime.teacher_factory()
        factory.verify_original(layers)
    completed = []
    started = time.time()
    for index, original in enumerate(layers):
        if index >= args.max_blocks:
            break
        directory = root / 'blocks' / f'{index:02d}'
        directory.mkdir(parents=True, exist_ok=True)
        block_epochs = c.EPOCHS[index]
        t0 = time.time()
        c.emit(root, 'block_start', block=index + 1, epochs=block_epochs)
        with memory.scope('teacher_targets', block=index + 1):
            teacher = c.build_teacher_block(original, index, factory)
            target = {split: c.forward_outputs(teacher, values, old)
                      for split, values in teacher_inputs.items()}
            del teacher
        base_records = c.load_records(args.base, index)
        if (directory / 'complete.json').exists():
            with memory.scope('resume_prefix', block=index + 1):
                saved = c.load_records(root, index)
                for name in c.PROJECTIONS:
                    c.assert_fixed_record(saved[name], base_records[name])
                exported = c.runtime.build_block(original, saved, stage='exported')
                for name in c.PROJECTIONS:
                    exported.get_submodule(name).materialize_weight()
                outputs = {split: c.forward_outputs(exported, values, old)
                           for split, values in student_inputs.items()}
                report = c.read(directory / 'report.json')
                (directory / 'checkpoint.pt.gz').unlink(missing_ok=True)
                del exported
        else:
            with memory.scope('student_setup', block=index + 1):
                block = c.build_single_block(original, base_records, index)
                names = c.assert_uv_theta(block)
                if len(names) != 21:
                    raise AssertionError('Each block must expose seven U/V pairs plus seven theta tensors')
                for name in c.PROJECTIONS:
                    c.assert_fixed_record(block.get_submodule(name).export_record(), base_records[name], initial=True)
                optimizer = c.make_optimizer(c.parameters(block), args.learning_rate, args.theta_learning_rate)
                checkpoint = directory / 'checkpoint.pt.gz'
                best = None
                best_mse = float('inf')
                best_epoch = 0
                updates = 0
                history = []
                first_epoch = 0
                update_seconds = 0.
                if checkpoint.exists():
                    state = c.load_training(checkpoint)
                    c.restore(block, state['current'])
                    c.restore_optimizer(optimizer, state['optimizer'])
                    best, best_mse, best_epoch = state['best'], state['best_mse'], state['best_epoch']
                    updates, history = state['updates'], state['history']
                    first_epoch = state['epoch'] + 1
                    update_seconds = state['update_seconds']
                    _trim_updates(directory / 'updates.jsonl', updates)
                    c.emit(root, 'block_resumed', block=index + 1, epoch=first_epoch, update=updates)
                    del state
            block_memory_mark = memory.mark()
            for epoch in range(first_epoch, block_epochs + 1):
                losses = []
                if epoch:
                    for batch_index, sample in enumerate(range(0, len(student_inputs['train']), args.batch_size)):
                        with memory.scope('train_update', block=index + 1, epoch=epoch, update=updates + 1, batch_size=args.batch_size):
                            tick = time.perf_counter()
                            records = student_inputs['train'][sample:sample + args.batch_size]
                            wanted = target['train'][sample:sample + args.batch_size]
                            optimizer.zero_grad(set_to_none=True)
                            output, batch = batching.forward_block_batch(block, records, old, device='cuda')
                            loss = batching.masked_mse_batch(output, wanted, records, old)
                            if not bool(torch.isfinite(loss)):
                                raise FloatingPointError('Nonfinite training loss')
                            loss.backward()
                            active = list(c.parameters(block).values())
                            if any(p.grad is None or not bool(torch.isfinite(p.grad).all()) for p in active):
                                raise FloatingPointError('Missing or nonfinite LoRA gradients')
                            gradient_norms = {}
                            if batch_index < 3 or (updates + 1) % 100 == 0:
                                for suffix in ('lowrank_U', 'lowrank_V', 'theta'):
                                    gradient_norms[suffix] = sum(float(p.grad.float().square().sum())
                                        for name, p in c.parameters(block).items() if name.endswith(suffix)) ** .5
                            if updates == 0 and gradient_norms['lowrank_U'] == 0:
                                raise RuntimeError('All U gradients are zero on the first observation')
                            norm = torch.nn.utils.clip_grad_norm_(active, 1., error_if_nonfinite=True)
                            optimizer.step()
                            updates += 1
                            value = float(loss.detach())
                            losses.append((value, len(records)))
                            seconds = time.perf_counter() - tick
                            update_seconds += seconds
                            row = dict(epoch=epoch, sample=sample, sample_end_exclusive=sample + len(records),
                                       batch_index=batch_index, batch_size=len(records), update=updates, loss=value,
                                       grad_norm=float(norm), gradient_norms=gradient_norms, seconds=seconds,
                                       trainable='U_V_theta')
                            if batch_index < 3:
                                row['theta_nonzero'] = sum(int(torch.count_nonzero(p))
                                    for name, p in c.parameters(block).items() if name.endswith('.theta'))
                            with (directory / 'updates.jsonl').open('a') as f:
                                f.write(json.dumps(row, allow_nan=False) + '\n')
                            if batch_index % 20 == 0:
                                c.emit(root, 'training', block=index + 1, **row)
                            del output, batch, loss
                row = dict(epoch=epoch, training_mse=(sum(value * count for value, count in losses) /
                    sum(count for _, count in losses)) if losses else None,
                    observations=sum(count for _, count in losses), optimizer_updates=len(losses))
                if epoch == 0 or epoch % 2 == 0 or epoch == block_epochs:
                    with memory.scope('development', block=index + 1, epoch=epoch):
                        _materialize(block)
                        row['development'], _ = candidate.score(block, student_inputs['validation'], target['validation'], old)
                        _release(block)
                        value = row['development']['mse']['mean']
                        if value < best_mse:
                            best, best_mse, best_epoch = c.snapshot(block), value, epoch
                history.append(row)
                # Every completed epoch is restartable, including odd epochs without development scoring.
                with memory.scope('checkpoint_save', block=index + 1, epoch=epoch):
                    c.save_training(checkpoint, dict(block=index, epoch=epoch, current=c.snapshot(block),
                        best=best, best_mse=best_mse, best_epoch=best_epoch, optimizer=optimizer.state_dict(),
                        updates=updates, update_seconds=update_seconds, history=history))
                c.write(directory / 'epochs.json', history)
                c.emit(root, 'epoch_complete', block=index + 1, epoch=epoch,
                       best_epoch=best_epoch, development_mse=best_mse)
            with memory.scope('export', block=index + 1):
                c.restore(block, best)
                saved = c.records(block)
                for name in c.PROJECTIONS:
                    c.assert_fixed_record(saved[name], base_records[name])
                    q.verify_export(block.get_submodule(name), saved[name])
                torch.save(dict(format='nested_block_v1', block=index, projections=saved), directory / 'packed.pt')
                exported = c.runtime.build_block(original, saved, stage='exported')
                for name in c.PROJECTIONS:
                    exported.get_submodule(name).materialize_weight()
                _materialize(block)
                outputs = {}
                with torch.no_grad():
                    for split, inputs in student_inputs.items():
                        outputs[split] = []
                        for sample, record in enumerate(inputs):
                            actual = old.block_forward(exported, record, 'cuda')
                            if split == 'validation' or sample < 10:
                                expected = old.block_forward(block, record, 'cuda')
                                if not torch.equal(actual, expected):
                                    raise AssertionError('Selected block/export outputs differ')
                            outputs[split].append(actual.detach().cpu().clone())
                c.save_training(directory / 'training.pt.gz', dict(selected=best, selected_epoch=best_epoch,
                    base=str(args.base), source_codes_scales_zeros_frozen=True,
                    effective_scales_learned=True, trainable='U_V_theta', rank=c.RANK, alpha=c.ALPHA,
                    batch_size=args.batch_size, prior_uv_only_history=None))
                validation_target = c.compare_outputs(outputs['validation'], target['validation'],
                    student_inputs['validation'], old, candidate)
            report = dict(block=index + 1, stage='single', teacher_kind='w4a4',
                trainable='U_V_theta', rank=c.RANK, alpha=c.ALPHA, batch_size=args.batch_size,
                trainable_from_first_update='U_V_theta', completed_epochs=block_epochs,
                updates=updates, selected_epoch=best_epoch,
                seconds=time.time() - t0, mean_update_seconds=update_seconds / updates if updates else None,
                validation_target=validation_target,
                all_validation_export_exact=True, all_projection_weights_and_codes_exact=True,
                source_scales_zeros_unchanged=True, effective_scales_learned=True,
                prior_uv_only_history=None, no_second_quantization_grid=True,
                peak_training_allocated_bytes=memory.peaks(since=block_memory_mark)['peak_allocated_bytes'],
                peak_training_reserved_bytes=memory.peaks(since=block_memory_mark)['peak_reserved_bytes'],
                legacy_peak_scope='train_development_checkpoint_export',
                pure_training_memory=memory.peaks(scopes=('train_update',), since=block_memory_mark),
                packed_bytes=(directory / 'packed.pt').stat().st_size,
                training_state_bytes=(directory / 'training.pt.gz').stat().st_size)
            c.write(directory / 'report.json', report)
            c.write(directory / 'complete.json', dict(complete=True, block=index,
                packed_sha256=c.digest(directory / 'packed.pt')))
            # The selected state and export are durable; an epoch optimizer is
            # only needed for the active, incomplete block.
            checkpoint.unlink(missing_ok=True)
            del block, exported, optimizer, best, saved
        if report['updates'] != 160 * block_epochs:
            raise RuntimeError('LoRA update budget differs from the confirmed 640-observation schedule')
        completed.append(report)
        for split in student_inputs:
            student_inputs[split] = c.advance(student_inputs[split], outputs[split], old)
            teacher_inputs[split] = c.advance(teacher_inputs[split], target[split], old)
        c.emit(root, 'block_complete', block=index + 1, seconds=time.time() - t0,
               selected_epoch=report['selected_epoch'])
        del target, outputs, base_records
        gc.collect()
        torch.cuda.empty_cache()
    c.write(root / 'summary.json', dict(complete=len(completed) == 32, stage='single',
        trainable='U_V_theta_from_first_update', rank=c.RANK, alpha=c.ALPHA,
        batch_size=args.batch_size, blocks=len(completed), train_count=640, validation_count=640,
        block_trainable_history={str(r['block']):r['trainable'] for r in completed},
        prior_uv_only_history=None, results=completed, seconds=time.time() - started,
        total_updates=sum(r['updates'] for r in completed), all_export_checks_exact=True,
        frozen_source_base=str(args.base), frozen_w4_teacher=str(args.teacher)))
    memory.close()
    c.emit(root, 'training_complete', blocks=len(completed), seconds=time.time() - started)


if __name__ == '__main__':
    main()
