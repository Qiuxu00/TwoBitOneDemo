"""Original RLDS selection/extraction with portable destinations.

The original SHA-pinned dataset, seed, shard ordering and per-task sampling
are retained. Transport errors abort instead of silently changing the selected
shards. Prefer the archived samples/manifest to replay the exact paper selection.
"""
import hashlib
import io
import json
import os
import pickle
import random
import struct
import sys
import time
from pathlib import Path
from .runtime import read, write, digest as sha

DATA_ID = 'openvla/modified_libero_rlds'
DATA_REV = '6ce6aaaaabdbe590b1eef5cd29c0d33f14a08551'
SUITES = ('libero_spatial', 'libero_goal', 'libero_10', 'libero_object')
ENDPOINTS = ('https://huggingface.co', 'https://hf-mirror.com')
ROOT = Path('data/extraction')
SAMPLES_DIR = Path('data/samples')

def event(name, **kw):
    row = dict(event=name, time_unix=time.time(), **kw)
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / 'preparation_events.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(row) + '\n')
    print(json.dumps(row), flush=True)

def fetch_ranges(repo,revision,name,path,expected,size,dataset=False):
    import requests
    from concurrent.futures import ThreadPoolExecutor
    tmp=path.with_name(path.name+'.fresh.partial')
    prefix=tmp.stat().st_size if tmp.exists() else 0
    path.parent.mkdir(parents=True,exist_ok=True)
    url=ENDPOINTS[0]+'/'+('datasets/' if dataset else '')+f'{repo}/resolve/{revision}/{name}?download=true'
    session=requests.Session();session.trust_env=False
    for attempt in range(4):
        query=url if attempt==0 else url+f'&fresh={time.time_ns()}'
        with session.get(query,headers={'Range':'bytes=0-0'},stream=True,timeout=(15,30)) as response:
            if response.status_code in (403,429) and attempt<3:
                time.sleep(3);continue
            response.raise_for_status();resolved=response.url;break
    import threading
    sessions=threading.local()
    chunk=8*1024**2
    def part(bounds):
        start,end=bounds
        for attempt in range(4):
            try:
                if not hasattr(sessions,'client'):
                    sessions.client=requests.Session();sessions.client.trust_env=False
                client=sessions.client
                with client.get(resolved,headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'},stream=True,timeout=(15,20)) as r:
                    r.raise_for_status()
                    assert r.status_code==206 and r.headers['Content-Range']==f'bytes {start}-{end}/{size}'
                    pieces=[];began=time.monotonic()
                    for piece in r.iter_content(1024**2):
                        pieces.append(piece)
                        if time.monotonic()-began>60:raise TimeoutError('Slow range transfer')
                    value=b''.join(pieces);assert len(value)==end-start+1
                    return value
            except Exception as error:
                event('range_retry',file=name,start=start,attempt=attempt+1,error_type=type(error).__name__)
                if attempt==3:raise
                time.sleep(attempt+1)
    event('parallel_download',file=name,resume_bytes=prefix,bytes=size,workers=6)
    with ThreadPoolExecutor(6) as pool,tmp.open('ab') as stream:
        while prefix<size:
            bounds=[(start,min(start+chunk,size)-1) for start in range(prefix,min(prefix+6*chunk,size),chunk)]
            for value in pool.map(part,bounds):stream.write(value);prefix+=len(value)
            stream.flush();event('download_progress',file=name,bytes=prefix,total=size)
    assert sha(tmp)==expected,'Model shard checksum mismatch'
    tmp.replace(path)

def fetch(repo,revision,name,path,expected,size=None,dataset=False):
    if size and size>16*1024**2 and expected:
        return fetch_ranges(repo,revision,name,path,expected,size,dataset)
    import requests
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.fresh.partial')
    error=None
    for attempt in range(6):
        endpoint=ENDPOINTS[(attempt//2)%len(ENDPOINTS)]
        url=f'{endpoint}/'+('datasets/' if dataset else '')+f'{repo}/resolve/{revision}/{name}?download=true'
        if attempt%2:url+=f'&fresh={time.time_ns()}'
        try:
            session=requests.Session()
            session.trust_env=(endpoint!='https://hf-mirror.com')
            offset=tmp.stat().st_size if tmp.exists() else 0
            if size and offset==size and sha(tmp)==expected:
                tmp.replace(path);return
            with session.get(url,headers={'Range':f'bytes={offset}-'} if offset else {},stream=True,timeout=(15,30)) as r:
                r.raise_for_status()
                if r.status_code!=206:offset=0
                event('download',file=name,endpoint=endpoint,resume_bytes=offset)
                with tmp.open('ab' if offset else 'wb') as f:
                    for part in r.iter_content(8*1024**2):f.write(part)
            if size and tmp.stat().st_size!=size:raise ValueError('download size mismatch: '+name)
            if expected and sha(tmp)!=expected:
                tmp.unlink();raise ValueError('download hash mismatch: '+name)
            tmp.replace(path);return
        except Exception as e:
            error=e;event('download_retry',file=name,error_type=type(e).__name__,attempt=attempt+1)
            time.sleep(min(10,attempt+1))
    raise error

def metadata():
    import requests
    p=ROOT/'dataset_source_metadata.json'
    if p.exists():return read(p)
    error=None
    for endpoint in ENDPOINTS:
        try:
            r=requests.get(f'{endpoint}/api/datasets/{DATA_ID}/revision/{DATA_REV}',params={'blobs':'true'},timeout=(15,30))
            r.raise_for_status();d=r.json();assert d['sha']==DATA_REV;write(p,d);return d
        except Exception as e:error=e
    raise error

def data():
    import numpy as np
    import tensorflow as tf
    from PIL import Image
    tf.config.set_visible_devices([],'GPU')
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    files=metadata()['siblings'];rng=random.Random(7)
    observations=[];images=[];wrists=[];states=[];tasks=[];teachers=[];sources=[]
    temp=SAMPLES_DIR/'source_shards';temp.mkdir(parents=True,exist_ok=True)
    # Official task descriptions supply stable suite-local task indices.
    from libero.libero import benchmark
    for suite in SUITES:
        bench=benchmark.get_benchmark_dict()[suite]()
        mapping={bench.get_task(i).language.strip():i for i in range(10)}
        chosen={i:[] for i in range(10)};seen=set()
        shards=[r for r in files if r['rfilename'].startswith(suite+'_no_noops/') and '-train.tfrecord-' in r['rfilename']]
        shards.sort(key=lambda r:r['rfilename']);rng.shuffle(shards)
        cache=SAMPLES_DIR/f'{suite}_selection.pkl'
        processed=set();suite_sources=[]
        if cache.exists():
            with cache.open('rb') as f:saved=pickle.load(f)
            chosen,seen,processed,suite_sources=saved
            sources.extend(suite_sources)
        for item in shards:
            name=item['rfilename'];path=temp/Path(name).name
            if all(len(v)==6 for v in chosen.values()):break
            if name in processed:continue
            expected=item.get('lfs',{}).get('sha256')
            fetch(DATA_ID,DATA_REV,name,path,expected,item.get('size'),dataset=True)
            source=dict(file=name,bytes=path.stat().st_size,sha256=sha(path));sources.append(source);suite_sources.append(source)
            with path.open('rb') as stream:
                offset=0
                while True:
                    header=stream.read(8)
                    if not header:break
                    length=struct.unpack('<Q',header)[0];stream.read(4);payload=stream.read(length);stream.read(4)
                    feature=tf.train.Example.FromString(payload).features.feature
                    instructions=feature['steps/language_instruction'].bytes_list.value
                    text=instructions[0].decode().strip();task=mapping[text]
                    payload_hash=hashlib.sha256(payload).hexdigest()
                    if len(chosen[task])<6 and payload_hash not in seen:
                        count=len(instructions);assert count>=8
                        steps=[round(j*(count-1)/7) for j in range(8)]
                        values=[]
                        for step in steps:
                            front=feature['steps/observation/image'].bytes_list.value[step]
                            wrist=feature['steps/observation/wrist_image'].bytes_list.value[step]
                            state=np.asarray(feature['steps/observation/state'].float_list.value[8*step:8*(step+1)],dtype=np.float32)
                            assert state.shape==(8,) and np.isfinite(state).all()
                            trajectory=f'{DATA_ID}/{DATA_REV}/{suite}/{Path(name).name}/{offset}'
                            row=dict(suite=suite,task_index=task,task_key=f'{suite}:{task}',task_description=text,
                                trajectory_id=trajectory,demo_id=trajectory,step_index=step,source_shard=name,
                                source_revision=DATA_REV,source_payload_sha256=payload_hash,
                                sample_id=hashlib.sha256(f'{trajectory}:{step}'.encode()).hexdigest()[:24],
                                normalization_key=suite+'_no_noops',source_main_sha256=hashlib.sha256(front).hexdigest(),
                                source_wrist_sha256=hashlib.sha256(wrist).hexdigest(),
                                source_observation_sha256=hashlib.sha256(front+wrist+state.tobytes()+text.encode()).hexdigest())
                            values.append((row,front,wrist,state,text))
                        chosen[task].append(values);seen.add(payload_hash)
                    offset+=length+16
            event('data_shard_extracted',suite=suite,trajectories={str(k):len(v) for k,v in chosen.items()})
            processed.add(name)
            with cache.with_suffix('.tmp').open('wb') as f:pickle.dump((chosen,seen,processed,suite_sources),f)
            cache.with_suffix('.tmp').replace(cache)
            path.unlink() # Only this new experiment's temporary, verified source copy.
            if all(len(v)==6 for v in chosen.values()):break
        assert all(len(v)==6 for v in chosen.values()),f'insufficient task coverage: {suite}'
        for task in range(10):
            rng.shuffle(chosen[task])
            for trajectory_index,values in enumerate(chosen[task]):
                for row,front,wrist,state,text in values:
                    row['split']='calibration' if trajectory_index<4 else 'validation'
                    row['source_split']='train'
                    if trajectory_index==0:teachers.append(row['sample_id'])
                    observations.append(row);images.append(np.asarray(Image.open(io.BytesIO(front)).convert('RGB')))
                    wrists.append(np.asarray(Image.open(io.BytesIO(wrist)).convert('RGB')));states.append(state);tasks.append(text)
        event('suite_data_complete',suite=suite,train=320,development=160)
    directory=SAMPLES_DIR
    np.savez_compressed(directory/'samples.npz',full_image=np.stack(images),wrist_image=np.stack(wrists),
                        state=np.stack(states),task_description=np.asarray(tasks))
    manifest=dict(config=dict(suite='all',seed=7),selection=observations,samples_file='samples.npz',
                  samples_sha256=sha(directory/'samples.npz'),sources=sources,teacher_sample_ids=teachers,
                  sampling='seed7_random_shard_order_first6_unique_trajectories_per_task_then_shuffle_4train_2development_8uniform_steps')
    write(directory/'manifest.json',manifest)
    return manifest

