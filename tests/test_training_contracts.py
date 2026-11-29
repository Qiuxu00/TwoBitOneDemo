"""Data leakage, trajectory counting and portable helper regression checks."""
import copy
import importlib
import json

import pytest

from w2a4_vla.training.block_ops import select_examples
from w2a4_vla.training.selection640 import make_selection


def source_selection():
    rows, teacher_ids = [], []
    for suite in ('libero_spatial', 'libero_goal', 'libero_10', 'libero_object'):
        for task in range(10):
            for trajectory in range(6):
                identity = f'{suite}:{task}:{trajectory}'
                for step in range(8):
                    sample = f'{identity}:{step}'
                    rows.append(dict(suite=suite, task_index=task, trajectory_id=identity,
                        demo_id=identity, sample_id=sample, step_index=step,
                        task_description=f'{suite} task {task}', source_split='train',
                        split='calibration' if trajectory < 4 else 'validation',
                        source_payload_sha256=identity, source_observation_sha256=sample,
                        source_main_sha256=sample + ':main', source_wrist_sha256=sample + ':wrist'))
                    if trajectory == 0:
                        teacher_ids.append(sample)
    def ordered(values):
        return [r for _, r in select_examples([(None, r) for r in values], len(values), balance_suites=True)]
    valid = ordered([r for r in rows if r['split'] == 'validation'])
    shared = dict(model_id='test-model', model_revision='test-revision',
        samples_manifest_sha256='manifest', checkpoint_manifest_sha256='checkpoint',
        validation_count=640, validation_provenance=valid)
    teacher_ids = set(teacher_ids)
    w4 = dict(shared, train_count=320, calibration_provenance=ordered([r for r in rows if r['sample_id'] in teacher_ids]))
    w2 = dict(shared, train_count=1280, calibration_provenance=ordered([r for r in rows if r['split'] == 'calibration']))
    return w4, w2, dict(selection=rows, teacher_sample_ids=list(teacher_ids))


def test_640_keeps_exact_320_prefix_and_independent_development():
    w4, w2, manifest = source_selection()
    train, valid, chosen = make_selection(w4, w2, manifest)
    assert train[:320] == w4['calibration_provenance']
    assert len(train) == len(valid) == 640
    assert valid == w4['validation_provenance']
    assert len({r['trajectory_id'] for r in train}) == 80
    assert not {r['trajectory_id'] for r in train} & {r['trajectory_id'] for r in valid}
    assert len(chosen) == 40


def test_modified_development_is_rejected():
    w4, w2, manifest = source_selection()
    w2 = copy.deepcopy(w2)
    w2['validation_provenance'].reverse()
    with pytest.raises(ValueError, match='development selection or order'):
        make_selection(w4, w2, manifest)


def test_capture_metadata_atomic_write(tmp_path):
    from w2a4_vla.training.capture import atomic_json
    target = tmp_path / 'capture.json'
    atomic_json(target, {'complete': True})
    assert json.loads(target.read_text()) == {'complete': True}


@pytest.mark.parametrize('recipe', ['main320', 'scale640'])
def test_portable_training_modules_import_without_model(recipe):
    for name in ('base_train', 'block_train', 'global_train', 'verify_global_no_row'):
        module = importlib.import_module(f'w2a4_vla.training.{recipe}.{name}')
        assert callable(module.main)
