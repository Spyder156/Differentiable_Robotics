"""Cache the frozen parent ACT's causal observation and planned row on recorded demos."""
import io
import json
import os
import struct
import sys
from pathlib import Path
import numpy as np

BASE=Path('/workspace/aktok/dec29_path_actor')
def extract():
    stream=os.fdopen(os.dup(1),'wb')
    os.dup2(2,1);sys.stdout=sys.stderr
    sys.path.insert(0,str(BASE/'code'))
    import torch
    from study import image,words,H
    from policy import Actor
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    parent=Actor().cuda().eval()
    parent.load_state_dict(torch.load('/tmp/continuity_grip/input/predictive_11.pt',weights_only=True))
    encoder=image();lang=words();design=json.loads((BASE/'inputs/design.json').read_text())['splits']
    for split in ['train','val']:
        rows=design[split] if split in design else design['validation']
        arrays={k:[] for k in ('x','target','task','episode','length')}
        with torch.inference_mode():
            for row in rows:
                with np.load(Path('/dev/shm/dec27_repr/episodes')/row['file']) as d:
                    action=torch.tensor(d['a'],device='cuda',dtype=torch.float32)
                    q=torch.tensor(d['q'],device='cuda',dtype=torch.float32)
                    z=encoder(torch.tensor(d['raw'],device='cuda',dtype=torch.float32)).half().float()
                n=len(q);previous=torch.cat((torch.zeros_like(action[:1]),action[:-1]),0)
                sensor=parent.observe(z[None],q[None],previous[None],lang[row['task']:row['task']+1])[0].float()
                starts=torch.arange(0,n,10,device='cuda')
                hist=sensor[(starts[:,None]+torch.arange(1-H,1,device='cuda')).clamp_min(0)]
                with torch.autocast('cuda',dtype=torch.bfloat16):proposal,_,_=parent.plan(hist)
                commands=parent.native(proposal.float())[:,:10].reshape(-1,7)[:n]
                age=(torch.arange(n,device='cuda')%10)/10.
                x=torch.cat([sensor,q,previous,commands,age[:,None]],-1)
                arrays['x'].append(x.cpu().numpy().astype('float16'))
                arrays['target'].append((action[:,6]>0).cpu().numpy())
                for k,v in [('episode',row['id']),('task',row['task']),('length',n)]:arrays[k].append(v)
        payload=io.BytesIO()
        np.savez_compressed(payload,x=np.concatenate(arrays.pop('x')),target=np.concatenate(arrays.pop('target')),**arrays)
        blob=payload.getvalue();stream.write(struct.pack('!Q',len(blob)));stream.write(blob);stream.flush()
        print(split,len(rows),flush=True)

def receive(folder):
    for name in ('train','val'):
        size=struct.unpack('!Q',sys.stdin.buffer.read(8))[0];assert 0<size<250_000_000
        blob=sys.stdin.buffer.read(size);assert len(blob)==size
        with np.load(io.BytesIO(blob)) as z:assert int(z['length'].sum())==len(z['x'])==len(z['target'])
        p=folder/(name+'.part');p.write_bytes(blob);p.replace(folder/(name+'.npz'))

if __name__=='__main__':
    if sys.argv[1]=='extract':extract()
    else:receive(Path(sys.argv[2]))
