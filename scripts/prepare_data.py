"""Prepare portable 320/640 training assets from the original sample archive."""
import argparse
import json
from pathlib import Path
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples-dir', required=True, type=Path, help='Original manifest.json and samples.npz directory')
    parser.add_argument('--checkpoint', required=True, type=Path, help='Original pinned BF16 OFT checkpoint, including download_manifest.json')
    parser.add_argument('--oft-repo', required=True, type=Path)
    parser.add_argument('--custom-llama-path', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--extract-rlds', action='store_true', help='Extract the pinned RLDS data before preparing assets; requires TensorFlow and LIBERO')
    parser.add_argument('--libero-repo', type=Path, help='Explicit local LIBERO checkout, required only with --extract-rlds')
    args = parser.parse_args(argv)
    from w2a4_vla.training.runtime import read, digest
    from w2a4_vla.training.block_ops import select_examples
    from w2a4_vla.training.selection640 import (atomic_json, make_selection, validate_disjoint, validate_rows, verify_npz)
    from w2a4_vla.runtime.checks import JOINT_MODEL, resolve_model_spec, verify_pinned_oft_sources
    samples = args.samples_dir.resolve()
    if args.extract_rlds:
        if args.libero_repo is None:
            parser.error('--extract-rlds requires --libero-repo')
        from w2a4_vla.training import extract_rlds
        sys.path.insert(0, str(args.libero_repo.resolve()))
        extract_rlds.SAMPLES_DIR = samples
        extract_rlds.ROOT = args.output_dir.resolve() / 'extraction'
        extract_rlds.data()
    manifest_path = samples / 'manifest.json'
    manifest = read(manifest_path)
    sample_file = (samples / manifest['samples_file']).resolve()
    if sample_file.parent != samples or digest(sample_file) != manifest['samples_sha256']:
        raise ValueError('Sample payload path/checksum differs from the original manifest')
    verify_npz(sample_file, len(manifest['selection']))
    full_train = [r for r in manifest['selection'] if r['split'] == 'calibration']
    valid = [r for r in manifest['selection'] if r['split'] == 'validation']
    validate_rows(full_train, split='calibration', trajectories_per_task=4)
    validate_rows(valid, split='validation', trajectories_per_task=2)
    validate_disjoint(full_train, valid)
    if any(r.get('source_revision') != '6ce6aaaaabdbe590b1eef5cd29c0d33f14a08551' for r in full_train + valid):
        raise ValueError('Observation dataset revision differs from the paper')
    selected_ids = set(manifest['teacher_sample_ids'])
    main_train = [r for r in full_train if r['sample_id'] in selected_ids]
    validate_rows(main_train, split='calibration', trajectories_per_task=1)

    def ordered(rows):
        return [row for _, row in select_examples([(None, r) for r in rows], len(rows), balance_suites=True)]

    checkpoint = args.checkpoint.resolve()
    download_manifest = checkpoint / 'download_manifest.json'
    checkpoint_manifest = read(download_manifest)
    spec = resolve_model_spec(JOINT_MODEL)
    if checkpoint_manifest.get('repo') != JOINT_MODEL or checkpoint_manifest.get('revision') != spec['revision']:
        raise ValueError('The original BF16 checkpoint revision differs from the paper')
    verify_pinned_oft_sources(args.oft_repo.resolve(), args.custom_llama_path.resolve())
    shared = dict(model_id=JOINT_MODEL, model_revision=spec['revision'], seed=7,
        checkpoint=str(checkpoint), checkpoint_manifest=str(download_manifest),
        checkpoint_manifest_sha256=digest(download_manifest),
        oft_repo=str(args.oft_repo.resolve()), custom_llama_path=str(args.custom_llama_path.resolve()),
        samples_dir=str(samples), samples_manifest_sha256=digest(manifest_path),
        suite='all', required_suites=['libero_spatial', 'libero_goal', 'libero_10', 'libero_object'],
        activation_bits=4, validation_count=640, validation_provenance=ordered(valid),
        calibration_provenance=ordered(main_train), train_count=320)
    teacher = dict(shared, weight_bits=4, epochs_by_block=[10, 10] + [3] * 28 + [10, 10])
    historical_base = dict(shared, calibration_provenance=ordered(full_train), train_count=1280,
        weight_bits=2, epochs_by_block=[10] * 3 + [6] * 26 + [10] * 3)
    train640, valid640, chosen = make_selection(teacher, historical_base, manifest)
    student = dict(shared, weight_bits=2, batch_size=4, rank=32, alpha=16, slide=0,
        epochs_by_block=[10] * 3 + [6] * 26 + [10] * 3)
    scale640 = dict(student, calibration_provenance=train640, validation_provenance=valid640,
        train_count=640, selected_trajectories=chosen)
    outputs = {'teacher_assets.json': teacher, 'main320_assets.json': student, 'scale640_assets.json': scale640}
    for filename, value in outputs.items():
        atomic_json(args.output_dir / filename, value)
    print(json.dumps(dict(complete=True, outputs=list(outputs), sample_manifest_sha256=digest(manifest_path),
        original_sample_payload_sha256=manifest['samples_sha256'], train_counts=[320, 640], validation_count=640)))


if __name__ == '__main__':
    main()
