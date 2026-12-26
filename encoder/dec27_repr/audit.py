"""Screen positional sensitivity and command-feedback dependence after the policy freeze."""
import json
from pathlib import Path
import numpy as np
import torch
from fit import ROOT,Policy,Bank,tensor,MODES,SEEDS


@torch.inference_mode()
def run():
    spec=json.loads((ROOT/'design.json').read_text())
    bank=Bank(spec['splits']['unseen'])
    with np.load('/workspace/aktok/text_clip.npz') as f:text=tensor(((f['tokens']*f['mask'][...,None]).sum(1)/f['mask'].sum(1)[:,None]).astype('float32'))
    # Use the first episode per instruction, unchanged across models. All age-0 resets are authentic.
    pick={}
    for group in bank.bounds:pick.setdefault(group[2],group)
    starts=np.array([x[0] for x in pick.values()]);tasks=list(pick);lens=np.array([x[1]//10*10 for x in pick.values()])
    end=int(lens.max());ticks=np.arange(end);indices=tensor(starts[:,None]+np.minimum(lens[:,None]-1,ticks[None]));mask=tensor(ticks[None]<lens[:,None])
    out={};full=[]
    for src,mode,width in MODES:
        key=f'{src}_{mode}_{width}';ck=torch.load(ROOT/'models'/(key+'_11.pt'),map_location='cuda',weights_only=True);n=ck['norm']
        net=Policy(mode,width).cuda().eval();net.load_state_dict(ck['weights'])
        x,q,prev=bank.input(indices,src,n);ref=(bank.arr['a'][indices]-n['am'])/n['as'];lang=text[tasks]
        y,d,g=net(x,q,prev,lang);held=net(x[:,:1].expand_as(x),q,prev,lang)[0]
        grid=x.clone();grid[:,:,1:]=grid[:,:,1:].flip(2);swapped=net(grid,q,prev,lang)[0]
        motor=[];actual=[];state=None;teacher_state=None;previous=prev[:,0]
        for i in range(end):
            a,state=net.step(x[:,i],q[:,i],previous,lang,state);motor.append(a)
            b,teacher_state=net.step(x[:,i],q[:,i],prev[:,i],lang,teacher_state);actual.append(b)
            previous=((a*n['as']+n['am']).clamp(-1,1)-n['am'])/n['as']
        motor=torch.stack(motor,1);stream=torch.stack(actual,1)
        err=float((y-stream).abs()[mask].max())
        if err>.001:raise ValueError(('Temporal leakage or numerical parity problem',key,err))
        obs={k:float(v.abs()[mask].mean()) for k,v in [('expert_previous',y-ref),('self_previous',motor-ref),('static_first_image',held-ref),('reverse_grid',swapped-ref),('reverse_output_delta',swapped-y),('persistence',prev-ref)]}
        real=mask[:,9::10]
        def spectrum(v):
            ev=torch.linalg.eigvalsh(torch.cov(v.float().T)).clamp_min(0).flip(0)
            return [float(ev[:3].sum()/ev.sum()),float(ev.sum().square()/ev.square().sum())]
        pooled=spectrum(g[real]);per_episode=np.array([spectrum(g[i,real[i]]) for i in range(len(real))])
        obs.update(prefix_max=err,goal_top3=pooled[0],goal_participation=pooled[1],median_within_episode_top3=float(np.median(per_episode[:,0])),median_within_episode_participation=float(np.median(per_episode[:,1])))
        out[key]=obs
    (ROOT/'diagnostics.json').write_text(json.dumps(dict(episodes=[v[3] for v in pick.values()],source='10 prespecified first held-out demonstrations, seed11; conditional replay uses only model-issued prior commands, while images and measured states follow the expert.',variants=out),indent=2))

if __name__=='__main__':
    torch.set_num_threads(2);torch.set_float32_matmul_precision('highest');run()

