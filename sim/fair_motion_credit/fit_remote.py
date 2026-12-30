"""Train paired physical-return clocks and send small immutable checkpoints to the HDD."""
import argparse
import hashlib
import io
import json
import os
import resource
from pathlib import Path
import struct
import sys
import tarfile
import time

wire=os.fdopen(os.dup(sys.stdout.fileno()),'wb',buffering=0)
os.dup2(sys.stderr.fileno(),sys.stdout.fileno())
import numpy as np
import torch
from calibrate import calibrate,encode,streaming_check
from learning import Dataset,SEEDS,train
from pixel_model import PixelActor


def send(name,data):
    h=hashlib.sha256(data).hexdigest()
    wire.write((json.dumps(dict(name=name,size=len(data),sha=h))+'\n').encode())
    wire.write(data)
    if sys.stdin.buffer.readline().strip().decode()!=h:raise EOFError('Unverified archive')
    return h


def checkpoint(state,mode,recipe,seed):
    buf=io.BytesIO()
    torch.save(dict(state={k:v.detach().cpu() for k,v in state.items()},mode=mode,recipe=recipe,seed=seed),buf)
    return buf.getvalue()


def receive():
    n=struct.unpack('>Q',sys.stdin.buffer.read(8))[0]
    assert n<750_000_000
    raw=sys.stdin.buffer.read(n);assert len(raw)==n
    contents={}
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:') as archive:
        for entry in archive:
            data=archive.extractfile(entry).read()
            if entry.name.endswith('.npz'):
                with np.load(io.BytesIO(data)) as z:contents[entry.name]=dict(z)
            else:contents[entry.name]=json.loads(data)
    return contents


def fit(weights):
    torch.manual_seed(11);torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    print('Source packet arriving',flush=True)
    data=receive();print('Source packet loaded; peak process RSS MiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,flush=True)
    cfg=data['configuration.json'];base=torch.load(weights,map_location='cpu',weights_only=True)['state']
    parent=PixelActor('fixed').cuda().eval()
    parent.load_state_dict(base)
    measured=Dataset(data['sensor.npz'],data['rewards.npz'])
    tapes=[v for k,v in sorted(data.items()) if k.startswith('rates/')]
    with torch.inference_mode():
        plans=[parent.native(parent.forecasts(encode(parent,t)[:,-1])) for t in tapes]
    for recipe in ('joint_binary','readout_binary','joint_speed','unified_binary'):
        for seed in SEEDS:
            for mode in ('direct','turn'):
                name=f'{recipe}_{mode}_{seed}'
                if name in cfg['resume']:continue
                print('Fit',name,flush=True);start=time.monotonic()
                model,final,meta=train(base,measured,mode,recipe,seed)
                rate=calibrate(model,tapes,plans if recipe!='unified_binary' else [None]*len(tapes))
                if recipe=='joint_binary' and seed==11:
                    meta['singleton_rate_validation']=streaming_check(parent,model,recipe,tapes,plans)
                meta.update(native_parent=cfg['parent'],source_receipt=cfg['source_receipt'],rate=rate,
                            seconds=time.monotonic()-start,source_protocol=cfg['protocol'])
                meta['peak_process_rss_mib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
                meta['gpu_peak_allocated_mib']=torch.cuda.max_memory_allocated()/2**20
                print('Complete',name,'seconds',round(meta['seconds'],1),'peak allocated MiB',round(meta['gpu_peak_allocated_mib']),flush=True)
                meta['sha256']=send(name+'.pt',checkpoint(model.state_dict(),mode,recipe,seed))
                meta['final240_unrated_sha256']=send(name+'.final240.pt',checkpoint(final,mode,recipe,seed))
                send(name+'.json',(json.dumps(meta,sort_keys=True,allow_nan=False)+'\n').encode())
                del model,final

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('weights',type=Path)
    fit(p.parse_args().weights)
