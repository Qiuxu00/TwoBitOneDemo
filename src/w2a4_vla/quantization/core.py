"""Exact group-64 W2A4 LWC, single-scale and W2-to-W4 LoRA representations."""
from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

FORMAT = 'w2a4_nested_lwc_v1'
GROUP = 64


def round_ste(x):
    return x.round().detach() + (x - x.detach())


def pack(x, bits=2):
    n = 8 // bits
    flat = x.detach().flatten().to(torch.uint8)
    if flat.numel() % n:
        flat = F.pad(flat, (0, -flat.numel() % n))
    lanes = flat.reshape(-1, n)
    result = torch.zeros(lanes.shape[0], dtype=torch.uint8, device=x.device)
    for i in range(n):
        result |= lanes[:, i] << (i * bits)
    return result


def unpack(x, count, bits=2):
    return torch.stack([(x >> shift) & ((1 << bits) - 1) for shift in range(0, 8, bits)], -1).flatten()[:count]


def activation(x):
    v = x.float().reshape(*x.shape[:-1], x.shape[-1] // GROUP, GROUP)
    low, high = v.amin(-1, keepdim=True).clamp(max=0), v.amax(-1, keepdim=True).clamp(min=0)
    scale = ((high - low) / 15).clamp_min(1e-8).bfloat16().float()
    zero = (-low / scale).round().clamp(0, 15)
    codes = (round_ste(v / scale) + zero).clamp(0, 15)
    return (scale * (codes - zero)).reshape_as(x).bfloat16()


def lwc_components(weight, logits, ste=True):
    v = weight.float().reshape(weight.shape[0], -1, GROUP)
    low = v.amin(-1) * logits[..., 0].sigmoid()
    high = v.amax(-1) * logits[..., 1].sigmoid()
    scale = ((high - low) / 3).clamp(1e-5, 1e4).bfloat16()
    zero = (-low / scale.float()).clamp(-1e4, 1e4).round()
    rounding = round_ste if ste else torch.round
    codes = (rounding(v / scale.float().unsqueeze(-1)) + zero.unsqueeze(-1)).clamp(0, 3)
    return codes, scale, zero


def record_metadata(module, kind):
    return dict(format=FORMAT, kind=kind, in_features=module.in_features, out_features=module.out_features,
        weight_shape=(module.out_features, module.in_features), w_bits=2, a_bits=4,
        w_group_size=GROUP, a_group_size=GROUP, hadamard_size=0, rounding='nearest_even',
        activation='dynamic_group64_minmax_include_zero_no_learned_clipping', activation_min_scale=1e-8,
        scale_dtype='bfloat16', zero_dtype='int16', compute_dtype='bfloat16',
        bias=None if module.bias is None else module.bias.detach().cpu().clone())


class LWCLinear(nn.Module):
    def __init__(self, linear, row_chunk=128):
        super().__init__()
        self.in_features, self.out_features = linear.in_features, linear.out_features
        assert self.in_features % GROUP == 0
        self.row_chunk = row_chunk
        self.w_bits,self.a_bits=2,4
        self.register_buffer('_decoded_weight',None,persistent=False)
        self.register_buffer('weight_source', linear.weight.detach().bfloat16().clone())
        self.register_buffer('bias', None if linear.bias is None else linear.bias.detach().bfloat16().clone())
        self.clip_logits = nn.Parameter(torch.full((self.out_features, self.in_features // GROUP, 2),
            4., dtype=torch.float32, device=linear.weight.device))

    def _rows(self, w, p):
        q, s, z = lwc_components(w, p)
        return (s.float().unsqueeze(-1) * (q - z.unsqueeze(-1))).reshape_as(w).bfloat16()

    def quantized_weight(self):
        values = []
        for start in range(0, self.out_features, self.row_chunk):
            w, p = self.weight_source[start:start+self.row_chunk], self.clip_logits[start:start+self.row_chunk]
            values.append(checkpoint(self._rows, w, p, use_reentrant=False)
                if torch.is_grad_enabled() else self._rows(w, p))
        return torch.cat(values)

    def forward(self, x):
        return F.linear(activation(x), self.quantized_weight() if self._decoded_weight is None else self._decoded_weight, self.bias)

    def materialize_weight(self):
        if self._decoded_weight is None:self._decoded_weight=self.quantized_weight()
        return self._decoded_weight

    def release_weight(self):self._decoded_weight=None

    @torch.no_grad()
    def export_record(self):
        q, s, z = lwc_components(self.weight_source, self.clip_logits, False)
        record = record_metadata(self, 'single')
        record.update(q2_packed=pack(q).cpu(), scale=s.cpu(), z2=z.to(torch.int16).cpu())
        return record


class AdaptedLinear(nn.Module):
    def __init__(self, base, grid=None, seed=7, rank=8, alpha=8., row_chunk=128):
        super().__init__()
        self.in_features, self.out_features = base['in_features'], base['out_features']
        self.rank, self.alpha, self.row_chunk = rank, alpha, row_chunk
        self.w_bits,self.a_bits=2,4
        self.register_buffer('_decoded_weight',None,persistent=False)
        self.kind = 'nested' if grid is not None else 'single'
        for name, value in [('source_q2', base['q2_packed']), ('source_scale', base['scale']),
                            ('z2', base['z2']), ('bias', base['bias'])]:
            self.register_buffer(name, None if value is None else value.detach().clone())
        if grid is not None:
            self.register_buffer('s4', grid['s4'].detach().bfloat16().clone())
            self.register_buffer('z4', grid['z4'].detach().to(torch.uint8).clone())
            initial = (base['scale'].float() / self.s4.float()).clamp(1e-5, 1e4).bfloat16()
        else:
            self.register_buffer('s4', None)
            self.register_buffer('z4', None)
            initial = base['scale'].clone()
        self.register_buffer('initial_scale', initial)
        self.theta = nn.Parameter(torch.zeros_like(initial, dtype=torch.float32))
        generator = torch.Generator(device='cpu').manual_seed(seed)
        v = torch.empty(rank, self.in_features, dtype=torch.float32).uniform_(
            -1 / math.sqrt(self.in_features), 1 / math.sqrt(self.in_features), generator=generator)
        self.lowrank_U = nn.Parameter(torch.zeros(self.out_features, rank, dtype=torch.bfloat16))
        self.lowrank_V = nn.Parameter(v.bfloat16())

    def components(self, start=0, end=None, *, ste=True, u=None, v=None, theta=None):
        end = self.out_features if end is None else end
        count = (end-start)*self.in_features
        source = unpack(self.source_q2[start*self.in_features//4:end*self.in_features//4], count).reshape(end-start, -1, GROUP).float()
        zero = self.z2[start:end].float()
        reference = self.source_scale[start:end].float().unsqueeze(-1) * (source-zero.unsqueeze(-1))
        u = self.lowrank_U[start:end] if u is None else u
        v = self.lowrank_V if v is None else v
        theta = self.theta[start:end] if theta is None else theta
        with torch.autocast(device_type=u.device.type,enabled=False):
            delta = ((u.float() @ v.float()) * (self.alpha/self.rank)).reshape_as(reference)
        value = reference + delta
        scale = (self.initial_scale[start:end].float() * theta.exp()).clamp(1e-5, 1e4).bfloat16()
        real_scale = scale.float() if self.kind == 'single' else scale.float() * self.s4[start:end].float()
        rounding = round_ste if ste else torch.round
        q2 = (rounding(value/real_scale.unsqueeze(-1)) + zero.unsqueeze(-1)).clamp(0, 3)
        if self.kind == 'nested':
            before = rounding(scale.float().unsqueeze(-1)*(q2-zero.unsqueeze(-1))) + self.z4[start:end].float().unsqueeze(-1)
            q4 = before.clamp(0, 15)
            weight = self.s4[start:end].float().unsqueeze(-1)*(q4-self.z4[start:end].float().unsqueeze(-1))
        else:
            q4 = before = None
            weight = scale.float().unsqueeze(-1)*(q2-zero.unsqueeze(-1))
        return dict(q2=q2, q4=q4, preclamp_q4=before, scale=scale,
                    weight=weight.reshape(end-start,self.in_features).bfloat16())

    def _rows(self, start, end, u, v, theta):
        return self.components(start, end, u=u, v=v, theta=theta)['weight']

    def quantized_weight(self):
        values = []
        for start in range(0, self.out_features, self.row_chunk):
            end = min(start+self.row_chunk, self.out_features)
            args = (start,end,self.lowrank_U[start:end],self.lowrank_V,self.theta[start:end])
            values.append(checkpoint(self._rows,*args,use_reentrant=False)
                          if torch.is_grad_enabled() else self._rows(*args))
        return torch.cat(values)

    def forward(self,x):
        return F.linear(activation(x),self.quantized_weight() if self._decoded_weight is None else self._decoded_weight,self.bias)

    def materialize_weight(self):
        if self._decoded_weight is None:self._decoded_weight=self.quantized_weight()
        return self._decoded_weight

    def release_weight(self):self._decoded_weight=None

    @torch.no_grad()
    def export_record(self):
        qs, ss = [], []
        for start in range(0,self.out_features,self.row_chunk):
            c=self.components(start,min(start+self.row_chunk,self.out_features),ste=False)
            qs.append(c['q2'].to(torch.uint8).cpu()); ss.append(c['scale'].cpu())
        record=record_metadata(self,self.kind)
        record.update(q2_packed=pack(torch.cat(qs)), scale=torch.cat(ss),z2=self.z2.cpu().clone())
        if self.kind=='nested':
            record.update(s4=self.s4.cpu().clone(),z4_packed=pack(self.z4,4).cpu())
        return record


class ExportedLinear(nn.Module):
    def __init__(self, record):
        super().__init__()
        assert record['format']==FORMAT
        self.in_features,self.out_features=record['in_features'],record['out_features']
        self.kind,self.w_bits,self.a_bits=record['kind'],2,4
        for name in ('q2_packed','scale','z2','bias','s4','z4_packed'):
            value=record.get(name)
            self.register_buffer(name,None if value is None else value.detach().clone())
        self.register_buffer('_decoded_weight',None,persistent=False)
        self.register_buffer('_table',None,persistent=False)

    def table(self):
        if self._table is None:
            z4=unpack(self.z4_packed,self.z2.numel(),4).reshape_as(self.z2).float()
            slots=torch.arange(4,device=self.scale.device,dtype=torch.float32)
            self._table=(torch.round(self.scale.float().unsqueeze(-1)*(slots-self.z2.float().unsqueeze(-1)))
                         +z4.unsqueeze(-1)).clamp(0,15).to(torch.uint8)
        return self._table

    def decode_codes(self):
        q2=unpack(self.q2_packed,self.out_features*self.in_features).reshape(self.out_features,-1,GROUP)
        if self.kind=='nested':
            q4=torch.gather(self.table(),-1,q2.long())
            return q2,q4
        return q2,None

    def decode_weight(self):
        q2,q4=self.decode_codes()
        if self.kind=='nested':
            z4=unpack(self.z4_packed,self.z2.numel(),4).reshape_as(self.z2).float()
            value=self.s4.float().unsqueeze(-1)*(q4.float()-z4.unsqueeze(-1))
        else:
            value=self.scale.float().unsqueeze(-1)*(q2.float()-self.z2.float().unsqueeze(-1))
        return value.reshape(self.out_features,self.in_features).bfloat16()

    def materialize_weight(self):
        if self._decoded_weight is None:
            self._decoded_weight=self.decode_weight()
        return self._decoded_weight

    def release_weight(self):
        self._decoded_weight=None

    def forward(self,x):
        weight=self._decoded_weight if self._decoded_weight is not None else self.decode_weight()
        return F.linear(activation(x),weight,self.bias)


def teacher_grid(record):
    shape=tuple(record['weight_group_shape'])
    return dict(s4=record['weight_scales'].clone(),
                z4=unpack(record['weight_zeros_packed'],math.prod(shape),4).reshape(shape))


@torch.no_grad()
def verify_export(module,record):
    loaded=ExportedLinear(record).to(next(module.buffers()).device)
    expected=module.quantized_weight()
    assert torch.equal(expected,loaded.decode_weight()),'Exported weights differ'
    if isinstance(module,AdaptedLinear):
        q2,q4=loaded.decode_codes()
        for start in range(0,module.out_features,module.row_chunk):
            end=min(start+module.row_chunk,module.out_features)
            c=module.components(start,end,ste=False)
            assert torch.equal(c['q2'].to(torch.uint8),q2[start:end])
            if q4 is not None:
                assert torch.equal(c['q4'].to(torch.uint8),q4[start:end]),'Lookup differs from training mapping'
    return loaded
