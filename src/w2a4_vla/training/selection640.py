"""Expand the original 320 observations to 640 without changing held-out data.

Only new JSON files are written. The original complete samples.npz is reused.
The first 320 training rows keep their exact original order; the second pass
appends the second original training trajectory for every task.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import struct
import zipfile

SUITES = ('libero_spatial', 'libero_goal', 'libero_10', 'libero_object')
TASKS = {(suite, index) for suite in SUITES for index in range(10)}
EPOCHS = [10] * 3 + [6] * 26 + [10] * 3
REQUIRED_ARRAYS = ('full_image', 'wrist_image', 'state', 'task_description')


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            result.update(chunk)
    return result.hexdigest()


def object_digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()


def atomic_json(path, value):
    """Refuse to replace a different existing selection/report on a rerun."""
    path = Path(path)
    if path.exists():
        require(read(path) == value, f'Existing output differs: {path}')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
        allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def task_key(row):
    return row['suite'], row['task_index']


def validate_rows(rows, *, split, trajectories_per_task):
    require(isinstance(rows, list), f'{split}: rows must be a list')
    require(len(rows) == 40 * trajectories_per_task * 8, f'{split}: wrong observation count')
    tasks, samples, payload_to_trajectory = {}, set(), {}
    for row in rows:
        require(row['split'] == split, f'{split}: inconsistent split marker')
        require(row['source_split'] == 'train', f'{split}: wrong dataset source split')
        require(row['sample_id'] not in samples, f'{split}: duplicate sample ID')
        samples.add(row['sample_id'])
        require(all(isinstance(row[key], str) and row[key] for key in (
            'trajectory_id', 'sample_id', 'source_payload_sha256',
            'source_observation_sha256', 'source_main_sha256', 'source_wrist_sha256')),
            f'{split}: missing source identity')
        payload = row['source_payload_sha256']
        require(payload_to_trajectory.setdefault(payload, row['trajectory_id']) == row['trajectory_id'],
                f'{split}: repeated payload assigned to different trajectories')
        tasks.setdefault(task_key(row), {}).setdefault(row['trajectory_id'], []).append(row)
    require(set(tasks) == TASKS, f'{split}: requires the original four suites and 40 tasks')
    for key, trajectories in tasks.items():
        require(len(trajectories) == trajectories_per_task, f'{split}: wrong trajectory count at {key}')
        for trajectory, values in trajectories.items():
            require(len(values) == 8 and len({v['step_index'] for v in values}) == 8,
                    f'{split}: requires eight distinct timestamps: {trajectory}')
            require(len({v['source_payload_sha256'] for v in values}) == 1,
                    f'{split}: inconsistent trajectory payload')
    return tasks


def validate_disjoint(train, valid):
    for key in ('sample_id', 'trajectory_id', 'source_payload_sha256'):
        require(not {r[key] for r in train} & {r[key] for r in valid},
                f'Training/development overlap in {key}')


def make_selection(w4, w2, manifest):
    """Pure metadata checks and deterministic selection, usable without NumPy."""
    original = w4['calibration_provenance']
    full = w2['calibration_provenance']
    valid = w4['validation_provenance']
    validate_rows(original, split='calibration', trajectories_per_task=1)
    validate_rows(full, split='calibration', trajectories_per_task=4)
    validate_rows(valid, split='validation', trajectories_per_task=2)
    require(w2['validation_provenance'] == valid, 'W2/W4 development selection or order differs')
    for key in ('model_id', 'model_revision', 'samples_manifest_sha256', 'checkpoint_manifest_sha256'):
        require(w4.get(key) is not None and w4[key] == w2.get(key), f'W2/W4 source identity differs: {key}')
    require((w4.get('train_count'), w4.get('validation_count')) == (320, 640), 'Wrong source W4 counts')
    require((w2.get('train_count'), w2.get('validation_count')) == (1280, 640), 'Wrong source W2 counts')
    selection = manifest['selection']
    require(len(selection) == 1920, 'Complete original manifest must contain 1920 observations')
    lookup = {row['sample_id']: row for row in selection}
    require(len(lookup) == len(selection), 'Duplicate IDs in the complete manifest')
    manifest_train = [row for row in selection if row['split'] == 'calibration']
    manifest_valid = [row for row in selection if row['split'] == 'validation']
    tasks = validate_rows(manifest_train, split='calibration', trajectories_per_task=4)
    validate_rows(manifest_valid, split='validation', trajectories_per_task=2)
    validate_disjoint(manifest_train, manifest_valid)
    require({r['sample_id'] for r in full} == {r['sample_id'] for r in manifest_train},
            'W2 training does not cover the complete original manifest')
    require({r['sample_id'] for r in valid} == {r['sample_id'] for r in manifest_valid},
            'Development does not cover the original manifest')
    for row in original + full + valid:
        require(lookup.get(row['sample_id']) == row,
                f'Source observation metadata/hash differs: {row["sample_id"]}')
    require(set(manifest['teacher_sample_ids']) == {r['sample_id'] for r in original}
            and len(manifest['teacher_sample_ids']) == 320, 'Original W4 selection differs from manifest teacher samples')
    original_tasks = {}
    task_order = []
    for row in original:
        key = task_key(row)
        if key not in original_tasks:
            original_tasks[key] = row['trajectory_id']
            task_order.append(key)
    added, chosen_trajectories = [], []
    for key in task_order:
        # Dict order here follows the original dataset manifest, not a new shuffle.
        ids = list(tasks[key])
        require(ids[0] == original_tasks[key], f'Teacher trajectory is not the first original training trajectory: {key}')
        added.extend(tasks[key][ids[1]])
        chosen_trajectories.append(dict(suite=key[0], task_index=key[1],
            retained_trajectory_id=ids[0], added_trajectory_id=ids[1]))
    train = list(original) + added
    validate_rows(train, split='calibration', trajectories_per_task=2)
    validate_disjoint(train, valid)
    require(train[:320] == original, 'Original 320 training rows or order changed')
    return train, list(valid), chosen_trajectories


def npy_header(stream):
    require(stream.read(6) == b'\x93NUMPY', 'Invalid NPY array header')
    version = tuple(stream.read(2))
    require(version in ((1, 0), (2, 0), (3, 0)), f'Unsupported NPY version: {version}')
    length_bytes = 2 if version == (1, 0) else 4
    length = struct.unpack('<H' if length_bytes == 2 else '<I', stream.read(length_bytes))[0]
    require(length <= 1 << 20, 'Unreasonable NPY header length')
    header = ast.literal_eval(stream.read(length).decode('utf-8' if version == (3, 0) else 'latin1'))
    require(isinstance(header, dict) and isinstance(header.get('shape'), tuple), 'Invalid NPY shape')
    require(isinstance(header.get('descr'), str) and 'O' not in header['descr'], 'Object arrays are not allowed')
    return dict(shape=list(header['shape']), dtype=header['descr'], fortran_order=header['fortran_order'])


def verify_npz(path, count):
    headers = {}
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        for name in REQUIRED_ARRAYS:
            entry = name + '.npy'
            require(names.count(entry) == 1, f'Missing or duplicate sample array: {entry}')
            with archive.open(entry) as stream:
                header = npy_header(stream)
            require(header['shape'] and header['shape'][0] == count, f'Sample-array row count differs: {name}')
            headers[name] = header
    for name in ('full_image', 'wrist_image'):
        h = headers[name]
        require(len(h['shape']) == 4 and h['shape'][-1] == 3 and h['dtype'].endswith('u1'),
                f'Invalid image array: {name}')
    require(headers['state']['shape'] == [count, 8] and headers['state']['dtype'].endswith('f4'),
            'Expected original float32 eight-component states')
    require(headers['task_description']['shape'] == [count]
            and 'U' in headers['task_description']['dtype'], 'Expected original Unicode task descriptions')
    return headers


def prepare(source_w4, source_w2, output, *, samples_dir=None, report=None):
    source_w4, source_w2, output = map(lambda p: Path(p).resolve(), (source_w4, source_w2, output))
    w4, w2 = read(source_w4), read(source_w2)
    directory = Path(samples_dir if samples_dir is not None else w4['samples_dir']).resolve()
    if samples_dir is None:
        require(directory == Path(w2['samples_dir']).resolve(), 'W2/W4 samples directories differ')
    manifest_path = directory / 'manifest.json'
    manifest_hash = digest(manifest_path)
    require(manifest_hash == w4['samples_manifest_sha256'] == w2['samples_manifest_sha256'],
            'Complete sample manifest hash differs from source assets')
    manifest = read(manifest_path)
    samples = (directory / manifest['samples_file']).resolve()
    require(samples.parent == directory and samples.suffix == '.npz', 'Unsafe or unexpected sample file path')
    source_paths = {source_w4, source_w2, manifest_path.resolve(), samples}
    report = Path(report).resolve() if report else output.with_name(output.stem + '_preparation.json')
    require(output not in source_paths and report not in source_paths and report != output,
            'New output/report must not replace source files or each other')
    train, valid, chosen = make_selection(w4, w2, manifest)
    samples_hash = digest(samples)
    require(samples_hash == manifest['samples_sha256'], 'samples.npz full SHA256 differs from original manifest')
    headers = verify_npz(samples, len(manifest['selection']))
    source_identity = dict(w4_assets_path=str(source_w4), w4_assets_sha256=digest(source_w4),
        w2_assets_path=str(source_w2), w2_assets_sha256=digest(source_w2),
        manifest_path=str(manifest_path), manifest_sha256=manifest_hash,
        samples_path=str(samples), samples_sha256=samples_hash,
        original_training_sha256=object_digest(w4['calibration_provenance']),
        original_validation_sha256=object_digest(w4['validation_provenance']))
    selection_identity = dict(format='640_no_slide_selection_v1', source=source_identity,
        rule='original_320_unchanged_prefix_then_second_original_training_trajectory_per_task',
        selected_training_sha256=object_digest(train), selected_validation_sha256=object_digest(valid),
        selected_trajectories=chosen)
    assets = dict(w4, samples_dir=str(directory), calibration_provenance=train,
        validation_provenance=valid, train_count=640, validation_count=640,
        max_calibration=640, max_validation=640, batch_size=4, weight_bits=2,
        activation_bits=4, epochs_by_block=EPOCHS, slide=0, rank=32, alpha=16,
        training_selection_20261114=selection_identity)
    evidence = dict(complete=True, source=source_identity, output_path=str(output),
        output_canonical_sha256=object_digest(assets), train_count=640, validation_count=640,
        suites=4, tasks=40, training_trajectories=80, validation_trajectories=80,
        observations_per_trajectory=8, original_training_preserved_as_exact_prefix=True,
        original_validation_preserved_exactly=True, all_metadata_records_equal_to_source=True,
        training_development_trajectories_and_payloads_disjoint=True,
        full_samples_file_sha256_verified=True, samples_array_headers=headers,
        observation_hash_verification='exact original provenance records plus full original samples.npz hash; source compressed-image bytes are not reconstructed from decoded arrays',
        selection=selection_identity)
    # Validate both destinations before either is written.
    for destination, value in ((output, assets), (report, evidence)):
        if destination.exists():
            require(read(destination) == value, f'Existing output differs: {destination}')
    atomic_json(output, assets)
    atomic_json(report, evidence)
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-w4', required=True, type=Path)
    parser.add_argument('--source-w2', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--samples-dir', type=Path, help='Optional relocated copy; all original hashes must match')
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    evidence = prepare(args.source_w4, args.source_w2, args.output,
        samples_dir=args.samples_dir, report=args.report)
    print(json.dumps(dict(complete=evidence['complete'], train_count=640, validation_count=640,
        training_trajectories=80, validation_trajectories=80,
        original_training_prefix_preserved=True, original_validation_unchanged=True,
        assets=str(args.output.resolve())), ensure_ascii=False))


if __name__ == '__main__':
    main()
