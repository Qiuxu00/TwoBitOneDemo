"""Shared runtime and artifact helpers; quantization semantics live in quantizers.py."""
from pathlib import Path
import copy
import gzip
import hashlib
import json
import os
import sys
import time

TEACHER = Path('artifacts/w4a4_teacher')
PROJECTIONS=('self_attn.q_proj','self_attn.k_proj','self_attn.v_proj','self_attn.o_proj',
             'mlp.gate_proj','mlp.up_proj','mlp.down_proj')


def read(path):return json.loads(Path(path).read_text())


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda:f.read(4*1024*1024),b''):h.update(part)
    return h.hexdigest()


def emit(root,event,**values):
    row=dict(event=event,time_unix=time.time(),**values)
    write(Path(root)/'progress.json',row)
    with (Path(root)/'events.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
    print(json.dumps(row,allow_nan=False),flush=True)


def setup(seed=7):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    os.environ.setdefault('TF_FORCE_GPU_ALLOW_GROWTH', 'true')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    import torch
    from . import model_loader as legacy, block_ops as old, capture as candidate
    old.configure_deterministic_runtime()
    legacy.seed_all(seed)
    torch.set_num_threads(4)
    return torch, legacy, old, candidate


def observations(assets,old,train_limit=None,validation_limit=None):
    from .samples import load_samples
    directory=Path(assets['samples_dir'])
    assert digest(directory/'manifest.json')==assets['samples_manifest_sha256']
    result={}
    for split,key,limit in [('calibration','train',train_limit),('validation','validation',validation_limit)]:
        lookup={r['sample_id']:(obs,r) for obs,r in load_samples(directory,split)}
        pairs=[lookup[r['sample_id']] for r in assets[split+'_provenance']]
        assert [r for _,r in pairs]==assets[split+'_provenance']
        result[key]=pairs if limit is None else old.select_examples(pairs,limit,balance_suites=True)
    assert not {r['source_payload_sha256'] for _,r in result['train']} & {r['source_payload_sha256'] for _,r in result['validation']}
    return result


def replace(block,name,module):
    parent,leaf=name.rsplit('.',1);setattr(block.get_submodule(parent),leaf,module)


def build_block(original,records=None,*,stage='lwc',grids=None,index=0,seed=7):
    from ..quantization.core import LWCLinear,AdaptedLinear,ExportedLinear
    block=copy.deepcopy(original).cpu().eval().requires_grad_(False)
    for j,name in enumerate(PROJECTIONS):
        if stage=='lwc':module=LWCLinear(block.get_submodule(name))
        elif stage=='exported':module=ExportedLinear(records[name])
        else:module=AdaptedLinear(records[name],None if grids is None else grids[name],seed=seed+index*7+j)
        replace(block,name,module)
    return block.cuda()


def parameters(block):
    return {name:p for name,p in block.named_parameters() if p.requires_grad}


def snapshot(block):return {name:p.detach().cpu().clone() for name,p in parameters(block).items()}


def restore(block,state):
    import torch
    with torch.no_grad():
        for name,p in parameters(block).items():p.copy_(state[name].to(p.device))


def save_training(path,state):
    import torch
    tmp=Path(str(path)+'.tmp')
    with gzip.open(tmp,'wb',compresslevel=3) as f:torch.save(state,f)
    tmp.replace(path)


def load_training(path):
    import torch
    with gzip.open(path,'rb') as f:return torch.load(f,map_location='cpu',weights_only=True)


def records(block):return {name:block.get_submodule(name).export_record() for name in PROJECTIONS}


def load_records(root,index):
    import torch
    folder=Path(root)/'blocks'/f'{index:02d}'
    marker=read(folder/'complete.json')
    assert digest(folder/'packed.pt')==marker['packed_sha256']
    return torch.load(folder/'packed.pt',map_location='cpu',weights_only=True)['projections']


def teacher_factory():
    from ..models.teacher import load_teacher
    factory=load_teacher(TEACHER)
    assert factory.identity['method']=='calibrate' and factory.identity['w_group']==64
    assert factory.manifest['complete']
    assert factory.manifest['model_id']=='moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10'
    return factory


def get_teacher(original,index,factory):
    from ..quantization.core import teacher_grid
    teacher=factory.build_block(original,index).cuda().eval().requires_grad_(False)
    grids={}
    for name in PROJECTIONS:
        module=teacher.get_submodule(name)
        groups=module.weight_scales.shape
        record=dict(weight_group_shape=tuple(groups),weight_scales=module.weight_scales.detach().cpu(),
                    weight_zeros_packed=module.weight_zeros_packed.detach().cpu())
        grids[name]=teacher_grid(record)
        module.materialize_weight()
    return teacher,grids


def forward_outputs(block,inputs,old):
    import torch
    with torch.no_grad():return [old.block_forward(block,r,'cuda').detach().cpu().clone() for r in inputs]


def compare_outputs(outputs,targets,inputs,old,candidate):
    values=[];relative=[]
    for y,t,r in zip(outputs,targets,inputs):
        loss=float(old.masked_mse(y,t,r[2]))
        energy=float(t.float()[r[2].bool()].square().mean().clamp_min(1e-12))
        values.append(loss);relative.append(loss/energy)
    return dict(mse=candidate.stats(values),relative_mse=candidate.stats(relative))


def advance(inputs,outputs,old):return [old.advance_input(r,y) for r,y in zip(inputs,outputs)]
