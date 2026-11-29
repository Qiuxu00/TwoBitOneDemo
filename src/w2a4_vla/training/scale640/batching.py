"""True minibatches of captured OFT records with sample-weighted losses.

Linear/MLP computations use one batch dimension. Attention retains each
observation's original sequence length, mask and rotary positions; padding
never contributes to reconstruction loss or becomes an attention key.
"""
from __future__ import annotations

from contextlib import contextmanager
import sys
import threading

import torch
from torch.nn import functional as functional


_state = threading.local()


@contextmanager
def attention_layout(batch):
    previous = getattr(_state, 'batch', None)
    _state.batch = batch
    try:
        yield
    finally:
        _state.batch = previous


class _FunctionalProxy:
    def __getattr__(self, name):
        return getattr(functional, name)

    def scaled_dot_product_attention(self, query, key, value, attn_mask=None,
                                     dropout_p=0., is_causal=False, **kwargs):
        batch = getattr(_state, 'batch', None)
        if batch is None or len(set(batch['lengths'])) == 1:
            return functional.scaled_dot_product_attention(
                query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
                is_causal=is_causal, **kwargs)
        outputs = []
        maximum = query.shape[-2]
        for index, length in enumerate(batch['lengths']):
            # The official OFT attention converts a captured causal mask into
            # its bidirectional last-row mask before this call. Use that
            # processed mask, rather than reintroducing the captured triangle.
            mask = (None if batch['original_attention_masks'][index] is None
                    else attn_mask[index:index + 1, :, :length, :length])
            result = functional.scaled_dot_product_attention(
                query[index:index + 1, :, :length, :],
                key[index:index + 1, :, :length, :],
                value[index:index + 1, :, :length, :],
                attn_mask=mask, dropout_p=dropout_p, is_causal=is_causal, **kwargs)
            outputs.append(functional.pad(result, (0, 0, 0, maximum - length)))
        return torch.cat(outputs, dim=0)


class _NamespaceProxy:
    def __init__(self, base, **overrides):
        self.base, self.overrides = base, overrides

    def __getattr__(self, name):
        return self.overrides[name] if name in self.overrides else getattr(self.base, name)


def install_attention(model):
    """Change only the imported attention module's function namespace."""
    modules = set()
    for layer in model.language_model.model.layers:
        module = sys.modules[type(layer.self_attn).__module__]
        if module.__name__ not in modules:
            proxy = _FunctionalProxy()
            module.F = proxy
            module.torch = _NamespaceProxy(torch, nn=_NamespaceProxy(torch.nn, functional=proxy))
            modules.add(module.__name__)
    return dict(modules=sorted(modules), true_minibatch=True,
                gradient_accumulation=False, attention='original_per_sample_length_and_mask')


def _common_value(values):
    first = values[0]
    for value in values[1:]:
        equal = (torch.equal(first, value) if isinstance(first, torch.Tensor)
                 and isinstance(value, torch.Tensor) else first == value)
        if not bool(equal):
            raise ValueError('Captured block argument differs outside sequence layout')
    return first


def collate_records(records, old, device='cuda'):
    if not records:
        raise ValueError('An empty observation batch is invalid')
    hidden_rows = [old.hidden_input(record) for record in records]
    lengths = [value.shape[1] for value in hidden_rows]
    maximum, width = max(lengths), hidden_rows[0].shape[-1]
    hidden = torch.zeros(len(records), maximum, width,
                         device=device, dtype=hidden_rows[0].dtype)
    valid = torch.zeros(len(records), maximum, device=device, dtype=torch.bool)
    positions = torch.zeros(len(records), maximum, device=device, dtype=torch.long)
    original_masks, cache_rows = [], []
    special = {'hidden_states', 'attention_mask', 'position_ids', 'cache_position', 'use_cache'}
    remaining = [{key: value for key, value in record[1].items() if key not in special}
                 for record in records]
    if any(set(row) != set(remaining[0]) for row in remaining):
        raise ValueError('Captured decoder keyword layout differs')
    kwargs = {key: old.move_tree(_common_value([row[key] for row in remaining]), device)
              for key in remaining[0]}
    tails = [tuple(record[0][1:]) if record[0] else () for record in records]
    if any(tails):
        raise ValueError('This OFT capture expects hidden_states as the sole positional argument')
    for index, (record, value, length) in enumerate(zip(records, hidden_rows, lengths)):
        if value.shape != (1, length, width):
            raise ValueError('Expected one captured observation with [1,T,D] hidden states')
        hidden[index, :length] = value[0].to(device)
        valid[index, :length] = record[2][0].to(device=device, dtype=torch.bool)
        position = record[1].get('position_ids')
        if position is None:
            position = torch.arange(length)
        positions[index, :length] = position.reshape(-1).to(device)
        cache = record[1].get('cache_position')
        if cache is not None:
            cache_rows.append(cache)
        mask = record[1].get('attention_mask')
        if mask is not None and (mask.ndim != 4 or mask.shape[0] != 1
                                 or mask.shape[-2:] != (length, length)):
            raise ValueError('Expected the captured additive [1,1,T,T] attention mask')
        original_masks.append(mask)
    if all(mask is None for mask in original_masks) and len(set(lengths)) == 1:
        attention = None
    else:
        attention = torch.full((len(records), 1, maximum, maximum),
            torch.finfo(hidden.dtype).min, device=device, dtype=hidden.dtype)
        for index, (length, mask) in enumerate(zip(lengths, original_masks)):
            attention[index, :, :length, :length] = 0 if mask is None else mask[0].to(device)
            # Padded queries remain finite; they are never used as real keys.
            if length < maximum:
                attention[index, :, length:, :length] = 0 if mask is None else mask[0, :, -1:, :].to(device)
    kwargs.update(attention_mask=attention, position_ids=positions, use_cache=False)
    if cache_rows:
        if len(cache_rows) != len(records):
            raise ValueError('Inconsistent captured cache_position presence')
        for cache, length in zip(cache_rows, lengths):
            if not torch.equal(cache.reshape(-1).cpu(), torch.arange(length)):
                raise ValueError('This noncached OFT path requires zero-based cache positions')
        kwargs['cache_position'] = torch.arange(maximum, device=device)
    return dict(hidden=hidden, kwargs=kwargs, valid=valid, lengths=lengths,
                original_attention_masks=original_masks)


def apply_block(block, hidden, batch, old):
    with attention_layout(batch):
        return old.hidden_output(block(hidden, **batch['kwargs']))


def forward_block_batch(block, records, old, device='cuda'):
    batch = collate_records(records, old, device)
    return apply_block(block, batch['hidden'], batch, old), batch


def masked_mse_batch(output, targets, records, old):
    """Mean of per-observation valid-token MSE, independent of text length."""
    values = []
    for index, (expected, record) in enumerate(zip(targets, records)):
        length = old.hidden_input(record).shape[1]
        values.append(old.masked_mse(output[index:index + 1, :length],
                                    expected.to(output.device), record[2]))
    return torch.stack(values).mean()


def action_features_batch(hidden, norm, spans):
    normalized = norm(hidden)
    return torch.cat([normalized[index:index + 1, start:end]
                      for index, (start, end) in enumerate(spans)], dim=0)
