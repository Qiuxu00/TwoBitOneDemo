"""Two real B4 LWC updates, without writing any formal base checkpoint."""
from pathlib import Path
import argparse
import gc
import time
import traceback

from . import common as c
from . import batching
import base_train


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--assets', type=Path, default=c.DEFAULT_ASSETS)
    parser.add_argument('--teacher', type=Path, default=c.DEFAULT_TEACHER)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report = dict(complete=False, formal_weights_written=False, lora=False, batch_size=4,
                  initialization='original_BF16_weights_clip_logits_4')
    try:
        torch, legacy, old, candidate = c.setup(args.teacher)
        assets = c.load_assets(args.assets)
        pairs = c.runtime.observations(assets, old)
        pairs = {split: rows[:4 if split == 'train' else 1] for split, rows in pairs.items()}
        model, initial = candidate.capture(assets, pairs, args.output, legacy, old)
        report['attention'] = batching.install_attention(model)
        records = initial['train']
        original = model.language_model.model.layers[0]
        report['sequence_lengths'] = [old.hidden_input(record).shape[1] for record in records]
        factory = c.runtime.teacher_factory()
        factory.verify_original(model.language_model.model.layers)
        teacher = c.build_teacher_block(original, 0, factory)
        target = c.forward_outputs(teacher, records, old)
        del teacher
        gc.collect()
        torch.cuda.empty_cache()
        block = base_train.build_base_block(original)
        named = c.parameters(block)
        for name in c.PROJECTIONS:
            module = block.get_submodule(name)
            if not torch.equal(module.weight_source.cpu(), original.get_submodule(name).weight.bfloat16().cpu()):
                raise AssertionError('Base initialization no longer uses original BF16 weights')
            if not bool((module.clip_logits == 4).all()):
                raise AssertionError('Clipping initialization changed')
        report['original_bf16_initialization_exact'] = True
        with torch.no_grad():
            output, batch = batching.forward_block_batch(block, records, old)
            singles = [old.block_forward(block, record, 'cuda') for record in records]
            errors = []
            for index, (single, record) in enumerate(zip(singles, records)):
                length = old.hidden_input(record).shape[1]
                value = output[index:index + 1, :length]
                error = value.float() - single.float()
                errors.append(dict(max_abs=float(error.abs().max()),
                    equal=bool(torch.equal(value, single)),
                    close=bool(torch.allclose(value, single, rtol=.015625, atol=.03125))))
            loss = batching.masked_mse_batch(output, target, records, old)
            reference_loss = torch.stack([old.masked_mse(
                output[index:index + 1, :old.hidden_input(record).shape[1]], wanted.cuda(), record[2])
                for index, (record, wanted) in enumerate(zip(records, target))]).mean()
            if not torch.equal(loss, reference_loss):
                raise AssertionError('The minibatch does not weight observations equally')
            if not all(row['close'] for row in errors):
                raise AssertionError('Batch/single forward exceeds established BF16 tolerance')
            report['batch_comparison'] = dict(observations=errors,
                equal_observation_weight_loss_exact=True, loss=float(loss))
        del output, batch, singles, value, error, loss, reference_loss
        optimizer = torch.optim.AdamW(named.values(), lr=.01, weight_decay=0)
        report['updates'] = []
        torch.cuda.reset_peak_memory_stats()
        for step in range(2):
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            begin = time.perf_counter()
            output, batch = batching.forward_block_batch(block, records, old)
            loss = batching.masked_mse_batch(output, target, records, old)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError('Nonfinite base probe loss')
            loss.backward()
            gradients = {name: dict(present=parameter.grad is not None,
                finite=parameter.grad is not None and bool(torch.isfinite(parameter.grad).all()),
                norm=None if parameter.grad is None else float(parameter.grad.float().norm()))
                for name, parameter in named.items()}
            if not all(row['present'] and row['finite'] for row in gradients.values()):
                raise FloatingPointError('Missing or nonfinite clipping gradients')
            if not any(row['norm'] > 0 for row in gradients.values()):
                raise RuntimeError('All base clipping gradients are zero')
            norm = torch.nn.utils.clip_grad_norm_(list(named.values()), 1., error_if_nonfinite=True)
            optimizer.step()
            torch.cuda.synchronize()
            report['updates'].append(dict(update=step + 1, loss=float(loss.detach()),
                gradients=gradients, gradient_norm=float(norm), seconds=time.perf_counter() - begin,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved()))
            del output, batch, loss
        saved = c.records(block)
        for name in c.PROJECTIONS:
            c.quantizers().verify_export(block.get_submodule(name), saved[name])
        exported = c.runtime.build_block(original, saved, stage='exported')
        with torch.no_grad():
            expected, _ = batching.forward_block_batch(block, records, old)
            actual, _ = batching.forward_block_batch(exported, records, old)
            if not torch.equal(actual, expected):
                raise AssertionError('Selected W2 export differs from LWC training forward')
        report.update(complete=True, all_projection_exports_exact=True,
                      batched_export_output_exact=True, trained_parameter_tensors=len(named),
                      assets_sha256=c.digest(args.assets))
        c.write(args.output / 'summary.json', report)
        print(report, flush=True)
    except Exception:
        report['error'] = traceback.format_exc()
        c.write(args.output / 'summary.json', report)
        raise


if __name__ == '__main__':
    main()
