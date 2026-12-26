"""Check the deployed cache and sealed teacher/student forward information."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from fit import ROOT, Policy,tensor
from unified_runtime import UnifiedMotor
from unified_fit import construct


@torch.no_grad()
def check(src):
    folder=ROOT/'unified'/src;spec=json.loads((ROOT/'design.json').read_text());r=spec['splits']['unseen'][0]
    with np.load(ROOT/'episodes'/r['file']) as f:x=tensor(f[src][:60].astype('float32'))[None];q=tensor(f['q'][:60])[None]
    results={}
    for p in sorted(folder.glob('*.pt')):
        ck=torch.load(p,map_location='cuda',weights_only=True);a,c=ck['architecture'],ck['clock'];n=ck['norm'];z=(q-n['qm'])/n['qs']
        with np.load('/workspace/aktok/text_clip.npz') as f:text=tensor(((f['tokens']*f['mask'][:,:,None]).sum(1)/f['mask'].sum(1)[:,None]).astype('float32'))[r['task']:r['task']+1]
        net=construct(a,c).eval();net.load_state_dict(ck['weights']);y=net(x,z,text)[0]
        xp=x.clone();xp[:,18:]=xp[:,18:].flip(1)+.7;qp=z.clone();qp[:,18:]=qp[:,18:].flip(1)+.3
        diff=float((y[:,:18]-net(xp,qp,text)[0][:,:18]).abs().max())
        item=dict(future_perturbation=diff,online=a!='teacher')
        if a!='teacher':
            sim=UnifiedMotor(p,ROOT/'projections.npz','/workspace/aktok/text_clip.npz');sim.reset(r['task'])
            streamed=torch.cat([sim.step_projected(x[:,t:t+1],z[:,t:t+1]) for t in range(60)],1)
            delta=float((y-streamed).abs().max());assert delta<.001 and diff<1.e-5,(p,delta,diff);item['streaming_max']=delta
        results[p.name]=item
    (folder/'runtime_audit.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source');a=p.parse_args();torch.set_num_threads(2);check(a.source)

