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
        fields={k:torch.as_tensor(s[k],device='cuda') for k in ('front','wrist','sensor_q','sensor_prev','language','held','age')}
    cfg=json.loads(sys.stdin.buffer.readline())
    out={}
    for model,sha in cfg['models'].items():
        n=struct.unpack('>Q',read(8))[0];payload=read(n);assert hashlib.sha256(payload).hexdigest()==sha
        ck=torch.load(io.BytesIO(payload),map_location='cpu',weights_only=True)
        m=PixelActor(ck['mode']).cuda().eval();m.load_state_dict(ck['state'])
        scores=[]
        with torch.inference_mode():
            for i in range(0,len(ids),16):
                bank={k:v[i:i+16] for k,v in fields.items()}
                h=m.encode(*(bank[k] for k in ('front','wrist','sensor_q','sensor_prev','language')))
                age=bank['age'].long().reshape(-1,1)
                u=m.logit(h,torch.full_like(age,HISTORY-1),age,bank['held'])[:,0]
                scores.extend(u.cpu().tolist())
        threshold=float(m.threshold)
        out[model]=dict(scores=scores,threshold=threshold,at_zero=[int(s>0) for s in scores],
                        at_rate=[int(s>threshold) for s in scores])
    print(json.dumps(dict(ids=ids,methods=out),allow_nan=False))

if __name__=='__main__':main()
