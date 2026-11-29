"""Run the paper's original training stages with explicit local assets."""
import argparse
import importlib
from pathlib import Path
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recipe', choices=('main320', 'scale640'), default='main320')
    parser.add_argument('--stage', choices=('teacher', 'base', 'block', 'verify-base', 'verify-global', 'global'), required=True)
    parser.add_argument('--assets', type=Path, required=True)
    parser.add_argument('--teacher', type=Path)
    parser.add_argument('--base', type=Path)
    parser.add_argument('--block-run', type=Path)
    parser.add_argument('--execution-verification', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if not args.assets.is_file():
        parser.error('--assets must point to a prepared local assets JSON')
    if args.stage == 'teacher':
        from w2a4_vla.training import teacher_train
        teacher_args = teacher_train.arguments([
            '--assets-config', str(args.assets.resolve()), '--output', str(args.output.resolve()),
            '--stage', 'calibrate', '--train-limit', '320', '--validation-limit', '640',
            '--epochs-by-block', str(Path(teacher_train.__file__).with_name('teacher_epochs.json'))])
        teacher_train.run(teacher_args)
        return
    if args.teacher is None:
        parser.error('--teacher is required for all student stages')
    if args.stage in ('block', 'verify-global', 'global') and args.base is None:
        parser.error('--base is required for this stage')
    if args.stage in ('verify-global', 'global') and args.block_run is None:
        parser.error('--block-run is required for this stage')
    if args.stage == 'global' and args.execution_verification is None:
        parser.error('Run --stage verify-global first, then supply --execution-verification')
    modules = {'base': 'base_train', 'block': 'block_train', 'global': 'global_train',
               'verify-base': 'verify_base_batch', 'verify-global': 'verify_global_no_row'}
    module = importlib.import_module(f'w2a4_vla.training.{args.recipe}.{modules[args.stage]}')
    passed = ['--assets', str(args.assets.resolve()), '--teacher', str(args.teacher.resolve()), '--output', str(args.output.resolve())]
    for key in ('base', 'block_run', 'execution_verification'):
        value = getattr(args, key)
        if value is not None:
            passed += ['--' + key.replace('_', '-'), str(value.resolve())]
    if args.stage == 'global':
        passed += ['--branch', 'action']
    previous = sys.argv
    try:
        sys.argv = [module.__file__, *passed]
        module.main()
    finally:
        sys.argv = previous


if __name__ == '__main__':
    main()
