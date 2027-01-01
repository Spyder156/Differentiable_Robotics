"""Measure actual WQ camera/mixer arithmetic under full and two-active-row B8 scheduling."""
import json
import time
from pathlib import Path

import numpy as np
import torch
from model import Policy
from native_env import Language,ROOT,rgb56
from native_run import atomic_json,digest


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    n=ROOT/'native'
    examples=sorted((n/'trials/warm_fixed_11_9600').glob('*.npz'))[::10]
    assert len(examples)==8
    path=ROOT/'weighting/frame/intention_11_5400.pt'
    policy=Policy.load(path,'cuda','intention','fixed')
    observer=policy.model.parent
    language=Language(n/'inputs')
    rgb=[];q=[];prev=[];goals=[]
    for p in examples:
        with np.load(p) as f:
            ticks=np.array([0,5,10,15,20,25,30,35,40,45,50,55])
            indices=np.searchsorted(f['frame_ticks'],ticks)
            assert np.array_equal(f['frame_ticks'][indices],ticks)
            rgb.append([[rgb56(view) for view in pair] for pair in f['frames'][indices]])
            q.append(f['q'][ticks])
            prev.append(np.stack([f['a'][t-1] if t else np.zeros(7,'f') for t in ticks]))
            goals.append(language(str(f['instruction'])))
    to=lambda values:torch.as_tensor(np.asarray(values),device='cuda')
    camera=to(rgb);robot=to(q);action=to(prev);text=to(goals)

    def run(ids):
        f=[];w=[]
        for t in range(12):
            pair=camera[ids,t]
            a,b=observer.frame_tokens(pair[:,0],pair[:,1])
            f.append(a);w.append(b)
        f=torch.stack(f,1);w=torch.stack(w,1)
        base=observer.encode_tokens(f,w,robot[ids],action[ids],text[ids])
        mixed=policy.model.mix(base)
        code,forecast=policy.model.open(mixed)
        return dict(front=f,wrist=w,base=base,mixed=mixed,issued_code=code,forecast=policy.model.native(forecast))
    all_rows=run(list(range(8)));max_error={k:0 for k in all_rows};mismatches={k:0 for k in all_rows}
    jaw_differences=0
    for j in range(0,8,2):
        ids=[j,j+1]+[j+1]*6
        test=run(ids)
        for k,x in test.items():
            d=x[:2]-all_rows[k][j:j+2]
            max_error[k]=max(max_error[k],float(d.abs().max()))
            mismatches[k]+=int(torch.count_nonzero(d))
        jaw_differences+=int(torch.count_nonzero(test['forecast'][:2,...,6]-all_rows['forecast'][j:j+2,...,6]))
    atomic_json(n/'padding_parity.json',dict(utc=time.time(),examples={p.stem:digest(p) for p in examples},
        weights=digest(path),batch_size=8,full_active=8,second_active=2,rgb_pairs=96,maximum_abs=max_error,
        different_scalar_outputs=mismatches,discrete_forecast_jaw_differences=jaw_differences,
        fixture='Real settled cameras from the archived 64-pixel display pairs, bicubically resized to the actor’s 56-pixel input. Exact actual q, previous commands and language. Fixed receipt verifies the GPU batch/filler operation, not re-encoding original full-resolution images. Native NPZ retains the original high-resolution hashes.'))


if __name__=='__main__':
    main()
