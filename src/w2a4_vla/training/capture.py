"""Original observation-to-block capture and reconstruction scoring."""
import gc
import json
import os
import time
from pathlib import Path

def atomic_json(path, value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    with temporary.open('w',encoding='utf8') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False); f.flush(); os.fsync(f.fileno())
    os.replace(temporary,path)

def emit(output,event,**kwargs):
    row=dict(event=event,unix_time=time.time(),**kwargs)
    atomic_json(output/'progress.json',row)
    with (output/'events.jsonl').open('a',encoding='utf8') as f:
        f.write(json.dumps(row,allow_nan=False)+'\n'); f.flush()
    print(json.dumps(row,allow_nan=False),flush=True)

def capture(config, observations, output, legacy, old):
    import numpy as np
    import torch
    cfg,model,head,proprio,processor,predict,metadata=legacy.initialize_teacher(config,output)
    atomic_json(output/'minimal_runtime_sources.json',metadata)
    context={}; pending=[]; inputs={}; actions={}
    def mask_hook(module,args,kwargs): context['mask']=kwargs.get('attention_mask')
    def input_hook(module,args,kwargs):
        if kwargs.get('use_cache',False) or kwargs.get('past_key_value') is not None:
            raise ValueError('Unexpected inference cache in block input')
        hidden=args[0] if args else kwargs['hidden_states']
        mask=context.get('mask')
        valid=torch.ones(hidden.shape[:2],dtype=torch.bool,device=hidden.device) if mask is None else mask.bool()
        if valid.shape!=hidden.shape[:2]: raise ValueError('Mask shape mismatch')
        pending.append((old.move_tree(args,'cpu'),old.move_tree(kwargs,'cpu'),valid.detach().cpu()))
    handles=[model.language_model.model.register_forward_pre_hook(mask_hook,with_kwargs=True),
             model.language_model.model.layers[0].register_forward_pre_hook(input_hook,with_kwargs=True)]
    try:
        for split,pairs in observations.items():
            inputs[split]=[]; actions[split]=[]
            for index,(obs,row) in enumerate(pairs):
                fresh={k:obs[k].copy() for k in ('full_image','wrist_image','state')}
                before=len(pending)
                with torch.inference_mode():
                    action=predict(old.prediction_config(cfg,model.norm_stats,row),model,processor,fresh,
                        obs['task_description'],action_head=head,proprio_projector=proprio,
                        noisy_action_projector=None,use_film=False)
                if len(pending)!=before+1: raise ValueError('First block not called exactly once')
                inputs[split].append(old.move_tree(pending.pop(),'cpu',clone=True))
                value=np.asarray(action,dtype=np.float64)
                if value.shape!=(8,7) or not np.isfinite(value).all(): raise ValueError('Invalid teacher action')
                actions[split].append(value)
                if (index+1)%20==0: emit(output,'capture',split=split,completed=index+1,total=len(pairs))
            np.save(output/f'original_teacher_{split}_actions.npy',np.stack(actions[split]))
    finally:
        for h in handles: h.remove()
    for component in (model,head,proprio):
        if component is not None: component.cpu()
    del head,proprio,processor,predict
    gc.collect(); torch.cuda.empty_cache()
    atomic_json(output/'capture.json',{'fresh_original_model_forward':True,
        'counts':{k:len(v) for k,v in inputs.items()},
        'shapes':{k:[list(old.hidden_input(v).shape) for v in vs] for k,vs in inputs.items()},
        'sources':metadata})
    return model,inputs

def stats(values):
    import numpy as np
    a=np.asarray(values,dtype=np.float64)
    if not np.isfinite(a).all(): raise FloatingPointError('Nonfinite block score')
    return {'count':len(a),'mean':float(a.mean()),'median':float(np.median(a)),
            'p95':float(np.quantile(a,.95)),'p99':float(np.quantile(a,.99)),
            'max':float(a.max()),'per_observation':a.tolist()}

def score(block,inputs,targets,old,keep_outputs=False):
    import torch
    losses=[]; relative=[]; outputs=[]
    with torch.no_grad():
        for record,target in zip(inputs,targets):
            actual=old.block_forward(block,record,'cuda')
            loss=old.masked_mse(actual,target.to('cuda'),record[2])
            valid=record[2].bool()
            energy=target.float()[valid].square().mean().clamp_min(1e-12)
            losses.append(float(loss)); relative.append(float(loss)/float(energy))
            if keep_outputs: outputs.append(actual.detach().cpu().clone())
    return dict(mse=stats(losses),relative_mse=stats(relative)),outputs
