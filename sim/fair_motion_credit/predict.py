"""Compute one-off counterfactual choices from sealed weights and observed prefix inputs only."""
import argparse
import hashlib
import io
import json
import struct
import sys
import tarfile
import numpy as np
import torch
from pixel_model import PixelActor,HISTORY


def main():
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    size=struct.unpack('>Q',sys.stdin.buffer.read(8))[0]
    def read(n):
        x=sys.stdin.buffer.read(n);assert len(x)==n;return x
    with np.load(io.BytesIO(read(size))) as s:
        ids=s['id'].tolist()
        suites=s['suite'].tolist();scene=s['scene'].tolist();stratum=s['stratum'].tolist();ages=s['age']
        task=[v.rsplit('_i',1)[0] for v in scene]
        donor=[]
        for i in range(len(ids)):
            pool=[j for j in range(len(ids)) if task[j]==task[i] and scene[j]!=scene[i] and stratum[j]==stratum[i]]
            donor.append(min(pool,key=lambda j:(abs(int(ages[j])-int(ages[i])),ids[j])) if pool else -1)
        fields={k:torch.as_tensor(s[k],device='cuda') for k in ('front','wrist','sensor_q','sensor_prev','language','held','age')}
    cfg=json.loads(sys.stdin.buffer.readline())
    out={}
    for model,sha in cfg['models'].items():
        n=struct.unpack('>Q',read(8))[0];payload=read(n);assert hashlib.sha256(payload).hexdigest()==sha
        ck=torch.load(io.BytesIO(payload),map_location='cpu',weights_only=True)
        m=PixelActor(ck['mode']).cuda().eval();m.load_state_dict(ck['state'])
        scores=[]
        swaps={k:[] for k in ('cameras','plan')} if ck['recipe']=='joint_binary' else {}
        with torch.inference_mode():
            for i in range(0,len(ids),16):
                bank={k:v[i:i+16] for k,v in fields.items()}
                h=m.encode(*(bank[k] for k in ('front','wrist','sensor_q','sensor_prev','language')))
                age=bank['age'].long().reshape(-1,1)
                u=m.logit(h,torch.full_like(age,HISTORY-1),age,bank['held'])[:,0]
                scores.extend(u.cpu().tolist())
                for swap in swaps:
                    donor_ix=donor[i:i+16];index=torch.as_tensor([max(0,j) for j in donor_ix],device='cuda')
                    hh=h
                    observed_plan=bank['held']
                    if swap=='cameras':
                        hh=m.encode(fields['front'][index],fields['wrist'][index],bank['sensor_q'],bank['sensor_prev'],bank['language'])
                    else:observed_plan=fields['held'][index]
                    v=m.logit(hh,torch.full_like(age,HISTORY-1),age,observed_plan)[:,0].cpu().tolist()
                    swaps[swap].extend([s if j>=0 else None for j,s in zip(donor_ix,v)])
        threshold=float(m.threshold)
        out[model]=dict(scores=scores,threshold=threshold,at_zero=[int(s>0) for s in scores],
                        at_rate=[int(s>threshold) for s in scores],matched_swaps=swaps)
    print(json.dumps(dict(ids=ids,methods=out,sensor_only_donors=[ids[i] if i>=0 else None for i in donor]),allow_nan=False))

if __name__=='__main__':main()
