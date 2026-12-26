"""Change all future observations and expert actions and inspect the earlier command."""
import json
import numpy as np
import torch
from fit import ROOT,Bank,Policy,tensor
from correct import sequence


@torch.no_grad()
def run():
    spec=json.loads((ROOT/'design.json').read_text());bank=Bank(spec['splits']['unseen'][:1])
    with np.load('/workspace/aktok/text_clip.npz') as f:text=tensor(((f['tokens']*f['mask'][...,None]).sum(1)/f['mask'].sum(1)[:,None]).astype('float32'))
    ix=torch.arange(50,device='cuda')[None];lang=text[bank.bounds[0][2]:bank.bounds[0][2]+1];results={}
    for p in list((ROOT/'models').glob('*.pt'))+list((ROOT/'correction').glob('*/*.pt')):
        d=torch.load(p,map_location='cuda',weights_only=True);net=Policy(d['mode'],d['width']).cuda().eval();net.load_state_dict(d['weights'])
        x,q,a=bank.input(ix,d['source'],d['norm'])
        def control(x,q,a):
            if 'training' in d:return sequence(net,x,q,lang,d['norm'],d['training'])[0]
            return net(x,q,a,lang)[0]
        baseline=control(x,q,a);changes=[]
        for t in (3,9,10,17,19,20,31):
            v,z,b=[v.clone() for v in (x,q,a)]
            for field in [v,z,b]:field[:,t+1:]=field[:,t+1:].flip(1)+.77
            delta=(baseline[:,:t+1]-control(v,z,b)[:,:t+1]).abs().max().item()
            if delta>1.e-5:raise ValueError((str(p),t,delta))
            changes.append(delta)
        results[str(p.relative_to(ROOT))]=changes
    (ROOT/'causality.json').write_text(json.dumps(dict(ticks=[3,9,10,17,19,20,31],episode=bank.bounds[0][3],maximum=max(max(x) for x in results.values()),checks=results)))
if __name__=='__main__':torch.set_num_threads(2);run()

