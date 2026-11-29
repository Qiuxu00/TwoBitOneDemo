"""Lossless export helpers for the original single-scale W2 packed format."""
from pathlib import Path
import hashlib
import json

PROJECTIONS = ('self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj',
               'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj')


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def validate_record(record):
    """Reject wrong precision, shape, invalid scales and training-only tensors."""
    import torch
    from .quantization.core import FORMAT
    if record.get('format') != FORMAT or record.get('kind') != 'single':
        raise ValueError('Expected the single-scale paper export')
    for key, value in {'w_bits': 2, 'a_bits': 4, 'w_group_size': 64, 'a_group_size': 64, 'hadamard_size': 0}.items():
        if record.get(key) != value:
            raise ValueError(f'Unsupported export field: {key}')
    if any(key in record for key in ('lowrank_U', 'lowrank_V', 'theta', 's4', 'z4_packed')):
        raise ValueError('Folded W2 export must not contain an adapter or second grid')
    rows, columns = record['out_features'], record['in_features']
    if not isinstance(rows, int) or not isinstance(columns, int) or rows <= 0 or columns <= 0 or columns % 64:
        raise ValueError('Invalid group-64 matrix shape')
    groups = (rows, columns // 64)
    packed, scale, zero = record['q2_packed'], record['scale'], record['z2']
    if packed.dtype != torch.uint8 or tuple(packed.shape) != ((rows * columns + 3) // 4,):
        raise ValueError('Invalid packed W2 code array')
    if tuple(scale.shape) != groups or scale.dtype != torch.bfloat16 or not bool(torch.isfinite(scale).all() and (scale > 0).all()):
        raise ValueError('Invalid BF16 per-group scale')
    if tuple(zero.shape) != groups or zero.dtype != torch.int16:
        raise ValueError('Invalid per-group zero points')
    bias = record.get('bias')
    if bias is not None and (tuple(bias.shape) != (rows,) or not bool(torch.isfinite(bias).all())):
        raise ValueError('Invalid bias')
    return record


def fold_projection(module):
    """Absorb U/V/theta using the training layer's exact W2 export path."""
    from .quantization.core import verify_export
    record = validate_record(module.export_record())
    verify_export(module, record)
    return record


def load_records(root, index):
    """Read and verify one original blocks/XX/packed.pt training artifact."""
    import torch
    if not 0 <= index < 32:
        raise ValueError('Decoder block index must be in [0, 32)')
    folder = Path(root) / 'blocks' / f'{index:02d}'
    marker = json.loads((folder / 'complete.json').read_text(encoding='utf-8'))
    path = folder / 'packed.pt'
    if digest(path) != marker['packed_sha256']:
        raise ValueError(f'Packed checkpoint checksum mismatch: block {index}')
    records = torch.load(path, map_location='cpu', weights_only=True)['projections']
    if set(records) != set(PROJECTIONS):
        raise ValueError('Expected exactly seven language projections')
    return {name: validate_record(record) for name, record in records.items()}
