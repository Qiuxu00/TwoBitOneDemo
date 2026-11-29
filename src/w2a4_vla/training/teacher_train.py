"""Two isolated teacher stages: joint W4/A4 clipping, then rank8 + group-scale LS4."""
from __future__ import annotations

import argparse
import gc
import gzip
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("assets-config", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--stage", choices=("calibrate",), required=True)
    p.add_argument("--base-teacher", type=Path)
    p.add_argument("--resume-completed-from", type=Path,
                   help="Reuse verified completed prefix blocks from an interrupted run into a new output")
    p.add_argument("--blocks", type=int, default=32)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--epochs-by-block",type=Path,required=True)
    p.add_argument("--train-limit", type=int, default=80)
    p.add_argument("--validation-limit", type=int, default=160)
    p.add_argument("--validation-every", type=int, default=2)
    p.add_argument("--clip-lr", type=float, default=.001)
    p.add_argument("--lowrank-lr", type=float, default=.0001)
    p.add_argument("--scale-lr", type=float, default=.001)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--row-chunk", type=int, default=128)
    return p.parse_args(argv)


def save_checkpoint(path, value):
    import torch
    temporary = path.with_suffix(path.suffix + ".tmp")
    with open(temporary, "wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=1, mtime=0) as stream:
            torch.save(value, stream)
        raw.flush()
        os.fsync(raw.fileno())
    os.replace(temporary, path)


def validate_resume_source(root, protocol, provenance):
    from ..models.teacher_protocol import digest, read_json
    root = Path(root).resolve()
    previous = read_json(root / "config.json")
    keys = ("format", "stage", "model_id", "model_revision", "weight_bits", "activation_bits",
            "w_group", "a_group", "hadamard", "epochs", "blocks", "train_limit", "validation_limit",
            "validation_every", "clip_lr", "lowrank_lr", "scale_lr", "seed", "row_chunk",
            "assets_config_sha256", "base_identity")
    if any(previous.get(key) != protocol.get(key) for key in keys):
        raise ValueError("Completed-prefix recovery requires identical quantization, data and training budget")
    if read_json(root / "provenance.json") != provenance:
        raise ValueError("Recovery observations differ")
    old_sources = {Path(path).name: value for path, value in previous["source_sha256"].items()}
    new_sources = {Path(path).name: value for path, value in protocol["source_sha256"].items()}
    for name in ("grouped_teacher.py", "grouped_quantizer.py", "group_scale_quantizer.py", "lowrank_quantizer.py", "capture.py"):
        if name not in old_sources or old_sources[name] != new_sources.get(name):
            raise ValueError(f"Recovery numerical implementation changed: {name}")
    result, gap = {}, False
    for index in range(protocol["blocks"]):
        folder = root / "blocks" / f"{index:02d}"
        if not (folder / "complete.json").exists():
            gap = True
            continue
        if gap:
            raise ValueError("Completed recovery blocks must form a contiguous prefix")
        entry = read_json(folder / "complete.json")
        report = read_json(folder / "report.json")
        if (entry.get("complete") is not True or entry.get("block") != index
                or entry.get("sha256") != digest(folder / "parameters.pt.gz")
                or report.get("original_weights_unchanged") is not True
                or report.get("compact_export_reload_exact") is not True
                or report.get("updates") != protocol["epochs"] * protocol["train_limit"]):
            raise ValueError("Incomplete, changed or invalid saved prefix block")
        result[index] = dict(folder=folder, entry=entry, report=report)
    if not result:
        raise ValueError("No complete prefix blocks available for recovery")
    return result


def run(args):
    for key in ("assets_config", "output"):
        setattr(args, key, getattr(args, key).resolve())
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Teacher stage requires a new empty output directory")
    if not 1 <= args.blocks <= 32 or not 0 <= args.epochs <= 20 or args.validation_every < 1:
        raise ValueError("Invalid finite teacher budget")
    args.output.mkdir(parents=True, exist_ok=True)
    from . import model_loader as legacy, block_ops as old, capture as helper
    from ..quantization.lowrank_quantizer import FP32StateAdam
    from ..models.grouped_teacher import (TEACHER_FORMAT, PROJECTIONS, tree_digest, parameter_state,
        make_trainable, export_records, frozen_from_records, read_checkpoint, rebuild_records, GroupedTeacher)
    from ..models.teacher_protocol import digest, read_json
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import torch
    atomic, emit = helper.atomic_json, helper.emit
    old.configure_deterministic_runtime()
    legacy.seed_all(args.seed)
    torch.set_num_threads(4)
    config = read_json(args.assets_config)
    epoch_schedule=read_json(args.epochs_by_block)
    assert len(epoch_schedule)==32 and all(1<=e<=10 for e in epoch_schedule)
    base = GroupedTeacher(args.base_teacher, allow_partial=args.blocks < 32) if args.stage == "ls" else None
    if base and (base.manifest["stage"] != "calibrate" or
            any(base.manifest[key] != config[key] for key in ("model_id", "model_revision"))):
        raise ValueError("LS4 must start from matching complete calibrated teacher")
    if base and len(base.rows) < args.blocks:
        raise ValueError("Base teacher has insufficient blocks")
    observations = legacy.load_observations(config)
    for split, limit in (("train", args.train_limit), ("validation", args.validation_limit)):
        observations[split] = old.select_examples(observations[split], limit)
        if {row["task_index"] for _, row in observations[split]} != set(range(10)):
            raise ValueError("Every split must cover all ten tasks")
    provenance = {key: [row for _, row in values] for key, values in observations.items()}
    # Reuse the proven historical splitter; retain full identities for independent auditing.
    if base and read_json(args.base_teacher / "provenance.json") != provenance:
        raise ValueError("Teacher stages must use identical observations")
    protocol = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    protocol.update(format=TEACHER_FORMAT, model_id=config["model_id"], model_revision=config["model_revision"],
        weight_bits=4, activation_bits=4, w_group=64, a_group=64, hadamard=0,
        original_weights_frozen=True, action_head="original_precision", rank=8 if base else None,
        activation_clips_frozen=bool(base), lowrank_inside_weight_quantization=bool(base),
        loss="complete_decoder_block_valid_token_MSE", target="original_own_prefix",
        candidate_input="own_serialized_selected_quantized_prefix", no_action_loss=True,
        clip_initial=.99, grad_clip=1., reconstruction_device="cuda", storage="lossless_gzip_parameters_with_exact_export_digest",
        source_sha256={str(path.relative_to(HERE.parent)): digest(path) for path in HERE.parent.rglob('*.py')}, assets_config_sha256=digest(args.assets_config),
        base_identity=None if base is None else base.identity)
    atomic(args.output / "config.json", protocol)
    atomic(args.output / "provenance.json", provenance)
    recovered = validate_resume_source(args.resume_completed_from, protocol, provenance) if args.resume_completed_from else {}
    if recovered:
        atomic(args.output / "recovery.json", dict(source=str(args.resume_completed_from.resolve()),
            source_config_sha256=digest(args.resume_completed_from / "config.json"),
            reused_blocks=list(recovered), unfinished_block_restarted_from_initialization=True))
    started = time.perf_counter()
    emit(args.output, "load_and_capture", stage=args.stage)
    model, initial = helper.capture(config, observations, args.output, legacy, old)
    layers = model.language_model.model.layers
    if len(layers) != 32:
        raise ValueError("Expected 32 original blocks")
    if base:
        base.verify_original(layers)
    original_inputs = initial
    candidate_inputs = {key: list(values) for key, values in initial.items()}
    reports, entries = [], []
    torch.cuda.reset_peak_memory_stats()
    for index in range(args.blocks):
        block_epochs=epoch_schedule[index]
        folder = args.output / "blocks" / f"{index:02d}"
        folder.mkdir(parents=True)
        began = time.perf_counter()
        original = layers[index].eval().requires_grad_(False)
        source_hash = tree_digest(original.state_dict())
        original.to("cuda")
        with torch.no_grad():
            targets = {split: [old.block_forward(original, r, "cuda").detach().cpu().clone() for r in records]
                       for split, records in original_inputs.items()}
        original.cpu()
        if index in recovered:
            saved = recovered[index]
            checkpoint = read_checkpoint(saved["folder"] / "parameters.pt.gz")
            if checkpoint["block"] != index or checkpoint["stage"] != args.stage:
                raise ValueError("Recovered checkpoint block/stage mismatch")
            records = rebuild_records(original, checkpoint, row_chunk=args.row_chunk)
            frozen = frozen_from_records(original, records)
            final, outputs = {}, {}
            for split in candidate_inputs:
                final[split], outputs[split] = helper.score(frozen, candidate_inputs[split], targets[split], old, True)
                if final[split]["mse"]["per_observation"] != saved["report"]["final"][split]["mse"]["per_observation"]:
                    raise AssertionError("Recovered prefix scores are not exactly reproducible")
            for filename in ("parameters.pt.gz", "epochs.json", "updates.jsonl", "first_gradients.json"):
                shutil.copy2(saved["folder"] / filename, folder / filename)
            report = dict(saved["report"], reused_from=str(saved["folder"]), fresh_optimizer_updates=0,
                          recovery_scores_exact=True, recovery_seconds=time.perf_counter() - began)
            atomic(folder / "report.json", report)
            entry = {key: value for key, value in saved["entry"].items() if key != "complete"}
            atomic(folder / "complete.json", dict(complete=True, **entry))
            reports.append(report)
            entries.append(entry)
            for split in candidate_inputs:
                original_inputs[split] = [old.advance_input(r, h) for r, h in zip(original_inputs[split], targets[split])]
                candidate_inputs[split] = [old.advance_input(r, h) for r, h in zip(candidate_inputs[split], outputs[split])]
            del frozen, records, checkpoint, targets, outputs
            gc.collect()
            torch.cuda.empty_cache()
            emit(args.output, "completed_block_recovered", block=index + 1, scores_exact=True)
            continue
        base_state = None
        if base:
            base_state = read_checkpoint(args.base_teacher / base.rows[index]["file"])["selected"]
        candidate = make_trainable(original, args.stage, base_state=base_state, index=index,
                                   seed=args.seed, row_chunk=args.row_chunk)
        named = [(name, param) for name, param in candidate.named_parameters() if param.requires_grad]
        expected = 21 if base else 14
        if len(named) != expected:
            raise ValueError(f"Expected {expected} trainable tensors, found {len(named)}")
        frozen_a = {name: candidate.get_submodule(name).activation_clip_logits.detach().clone() for name in PROJECTIONS}
        initial_params = parameter_state(candidate)
        if base:
            reference = base.build_block(original, index).cuda()
            for name in PROJECTIONS:
                reference.get_submodule(name).materialize_weight()
            with torch.no_grad():
                for record in candidate_inputs["validation"][:2]:
                    if not torch.equal(old.block_forward(candidate, record, "cuda"), old.block_forward(reference, record, "cuda")):
                        raise AssertionError("Zero-LoRA LS4 differs from calibrated base")
            del reference
            groups = [dict(params=[p for n, p in named if n.endswith(("lowrank_U", "lowrank_V"))], lr=args.lowrank_lr),
                      dict(params=[p for n, p in named if n.endswith("log_scale_delta")], lr=args.scale_lr)]
            optimizer = FP32StateAdam(groups)
        else:
            optimizer = torch.optim.Adam([p for _, p in named], lr=args.clip_lr, foreach=False)
        best_state, best_score, best_epoch = None, float("inf"), 0
        history = []
        for epoch in range(block_epochs + 1):
            online = []
            if epoch:
                for sample, (record, target) in enumerate(zip(candidate_inputs["train"], targets["train"])):
                    optimizer.zero_grad(set_to_none=True)
                    actual = old.block_forward(candidate, record, "cuda")
                    loss = old.masked_mse(actual, target.to("cuda"), record[2])
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite teacher reconstruction loss")
                    loss.backward()
                    if any(p.grad is None or not torch.isfinite(p.grad).all() for _, p in named):
                        raise FloatingPointError("Missing/nonfinite teacher gradient")
                    if epoch == 1 and sample == 0:
                        gradients = {n: dict(norm=float(p.grad.float().norm()), nonzero=int(torch.count_nonzero(p.grad))) for n, p in named}
                        if not any(row["nonzero"] for row in gradients.values()):
                            raise ValueError("All teacher gradients zero")
                        if base and any(not any(row["nonzero"] for n, row in gradients.items() if n.endswith(suffix))
                                        for suffix in ("lowrank_U", "log_scale_delta")):
                            raise ValueError("Missing LS4 low-rank or scale learning signal")
                        atomic(folder / "first_gradients.json", gradients)
                    norm = torch.nn.utils.clip_grad_norm_([p for _, p in named], 1., error_if_nonfinite=True)
                    optimizer.step()
                    if any(not torch.isfinite(p).all() for _, p in named):
                        raise FloatingPointError("Nonfinite teacher parameter")
                    value = float(loss.detach())
                    online.append(value)
                    with (folder / "updates.jsonl").open("a") as stream:
                        stream.write(json.dumps(dict(epoch=epoch, sample=sample, mse=value, gradient_norm=float(norm))) + "\n")
                    if sample % 20 == 0:
                        emit(args.output, "training", block=index + 1, epoch=epoch, sample=sample, mse=value)
                    del actual, loss
            row = dict(epoch=epoch, online_mse=helper.stats(online) if online else None)
            if epoch == 0 or epoch == block_epochs or epoch % args.validation_every == 0:
                records = export_records(candidate)
                frozen = frozen_from_records(original, records)
                with torch.no_grad():
                    for record in candidate_inputs["validation"][:2]:
                        if not torch.equal(old.block_forward(candidate, record, "cuda"), old.block_forward(frozen, record, "cuda")):
                            raise AssertionError("Exported W4 teacher differs from trainable forward")
                row["train_fixed"], _ = helper.score(frozen, candidate_inputs["train"], targets["train"], old)
                row["validation_fixed"], _ = helper.score(frozen, candidate_inputs["validation"], targets["validation"], old)
                value = row["validation_fixed"]["mse"]["mean"]
                if value < best_score:
                    best_score, best_epoch, best_state = value, epoch, parameter_state(candidate)
                del frozen, records
            history.append(row)
            atomic(folder / "epochs.json", history)
            emit(args.output, "epoch_complete", block=index + 1, epoch=epoch, best_epoch=best_epoch, best_mse=best_score)
        last_state = parameter_state(candidate)
        if best_epoch == block_epochs:
            best_state = last_state  # Shared storage preserves both labels without duplicate tensors.
        with torch.no_grad():
            for name, parameter in candidate.named_parameters():
                if name in best_state:
                    parameter.copy_(best_state[name].to(parameter.device))
        records = export_records(candidate)
        checkpoint = dict(format=TEACHER_FORMAT, stage=args.stage, seed=args.seed, block=index,
            selected_epoch=best_epoch, selected=best_state, last=last_state,
            original_block_sha256=source_hash, export_records_sha256=tree_digest(records))
        save_checkpoint(folder / "parameters.pt.gz", checkpoint)
        reloaded = read_checkpoint(folder / "parameters.pt.gz")
        reloaded_records = rebuild_records(original, reloaded, row_chunk=args.row_chunk)
        frozen = frozen_from_records(original, reloaded_records)
        checked = set()
        with torch.no_grad():
            for record, (_, identity) in zip(candidate_inputs["validation"], observations["validation"]):
                task = (identity["suite"],identity["task_index"])
                if task in checked:
                    continue
                if not torch.equal(old.block_forward(candidate, record, "cuda"), old.block_forward(frozen, record, "cuda")):
                    raise AssertionError("Compact serialized teacher reconstruction changed block outputs")
                checked.add(task)
        if checked != {(r["suite"],r["task_index"]) for _,r in observations["validation"]} or tree_digest(original.state_dict()) != source_hash:
            raise AssertionError("Incomplete reload checks or changed original weights")
        for name in PROJECTIONS:
            if not torch.equal(candidate.get_submodule(name).weight_reference.cpu(), original.get_submodule(name).weight):
                raise AssertionError("Frozen candidate reference W changed")
            if base and not torch.equal(candidate.get_submodule(name).activation_clip_logits, frozen_a[name]):
                raise AssertionError("LS4 changed frozen A clipping")
        final, outputs = {}, {}
        for split in candidate_inputs:
            final[split], outputs[split] = helper.score(frozen, candidate_inputs[split], targets[split], old, True)
        report = dict(block=index, stage=args.stage, selected_epoch=best_epoch, completed_epochs=block_epochs,
            updates=block_epochs * len(observations["train"]), final=final, original_block_sha256=source_hash,
            original_weights_unchanged=True, compact_export_reload_exact=True, checked_tasks=sorted(checked),
            selected_parameter_state_changed=tree_digest(initial_params) != tree_digest(best_state),
            seconds=time.perf_counter() - began, parameter_bytes=(folder / "parameters.pt.gz").stat().st_size,
            export_records_sha256=checkpoint["export_records_sha256"])
        atomic(folder / "report.json", report)
        entry = dict(block=index, file=str((folder / "parameters.pt.gz").relative_to(args.output)),
                     sha256=digest(folder / "parameters.pt.gz"), original_block_sha256=source_hash)
        atomic(folder / "complete.json", dict(complete=True, **entry))
        entries.append(entry)
        reports.append(report)
        for split in candidate_inputs:
            original_inputs[split] = [old.advance_input(r, h) for r, h in zip(original_inputs[split], targets[split])]
            candidate_inputs[split] = [old.advance_input(r, h) for r, h in zip(candidate_inputs[split], outputs[split])]
        del candidate, frozen, records, reloaded_records, checkpoint, reloaded, optimizer, named
        del targets, outputs, best_state, last_state, initial_params, frozen_a, base_state
        gc.collect()
        torch.cuda.empty_cache()
        emit(args.output, "block_complete", block=index + 1, best_epoch=best_epoch, validation_mse=best_score)
    manifest = dict(format=TEACHER_FORMAT, complete=args.blocks == 32, stage=args.stage,
        model_id=config["model_id"], model_revision=config["model_revision"], weight_bits=4, activation_bits=4,
        w_group=64, a_group=64, hadamard=0, action_head="original_precision", reconstruction_device="cuda",
        row_chunk=args.row_chunk, blocks=entries, original_weights_frozen=True,
        sources=protocol["source_sha256"], config_sha256=digest(args.output / "config.json"))
    atomic(args.output / "manifest.json", manifest)
    summary = dict(complete=True, full_teacher=args.blocks == 32, trained_blocks=args.blocks,
        optimizer_updates=sum(r["updates"] for r in reports),
        reused_completed_blocks=len(recovered),
        fresh_optimizer_updates=sum(r["updates"] for r in reports if not r.get("reused_from")),
        strict_all224_W4A4=args.blocks == 32, all_export_reload_checks_exact=True,
        last_block=reports[-1]["final"], seconds=time.perf_counter() - started,
        training_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        stored_parameter_bytes=sum(row["parameter_bytes"] for row in reports))
    atomic(args.output / "summary.json", summary)
    emit(args.output, "complete", **summary)


if __name__ == "__main__":
    args = arguments()
    # Existing output directories are never modified by a rejected invocation.
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(args.output)
    try:
        run(args)
    except Exception:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "FAILED.json").write_text(json.dumps(dict(complete=False, traceback=traceback.format_exc()), indent=2))
        raise
