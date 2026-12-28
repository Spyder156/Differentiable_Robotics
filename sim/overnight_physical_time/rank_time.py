"""Effective geometry dimensions and continuous-time sensitivity from frozen, common native prefixes."""
import json,time
import numpy as np
import torch
from audit_time import R,assemble,stat,write
from paths import PhysicalActor
from protocol_time import sha

def rank(x):
    x=x.float();x=x-x.mean(0);gram=x@x.T;ev=torch.linalg.eigvalsh(gram.double()).clamp_min(0).flip(0);w=ev/ev.sum().clamp_min(1e-12)
    return dict(dim=x.shape[1],n=len(x),entropy_rank=float((-w*w.clamp_min(1e-14).log()).sum().exp()),participation=float(1/w.square().sum()),top3=float(w[:3].sum()),trace_variance=float(ev.sum()/max(1,len(x)-1)))

@torch.inference_mode()
def run(net,rows):
    vectors={k:[] for k in ['raw','enriched','learned_residual','step','turn','emitted_turn']}
    norms=[];switch=[];jac=[]
    for idx in range(0,len(rows),24):
        rs=rows[idx:idx+24]
        z,q,a,t,lang=[torch.as_tensor(np.stack([r[k] for r in rs]),device='cuda').float() for k in range(2,7)];t=t*.05
        mem,e,pad,b,v=net.encode(z,q,a,t,lang,clock_view='revised')
        emitted=[]
        for k in range(3):
            m,ek,p=net.context_at(z[:,k:k+8],q[:,k:k+8],a[:,k:k+8],t[:,k:k+8],lang);emitted.append(ek[:,-1])
        ew=torch.stack(emitted,1)
        raw=(z[:,-1]-net.vm)/net.vs
        direction=lambda p:torch.nn.functional.normalize((p[:,-1]-p[:,-2]).float(),dim=-1,eps=1e-5)-torch.nn.functional.normalize((p[:,-2]-p[:,-3]).float(),dim=-1,eps=1e-5)
        diff=e[:,-1]-e[:,-2];xx=[raw,e[:,-1],e[:,-1]-raw,diff,direction(e),direction(ew)]
        for (name,bag),v in zip(vectors.items(),xx):bag.append(v)
        dirs=xx[-2:];norms.extend(diff.norm(dim=-1).tolist());switch.extend((.5*(dirs[0].norm(dim=-1)-dirs[1].norm(dim=-1))).tolist())
        # Motor reads true elapsed time even for unchanged sensors and a continuously applied nonzero action.
        held=a[:,-1:].expand_as(a).clone();held[...,0]=.35
        zz=z[:,-1:].expand_as(z);qq=q[:,-1:].expand_as(q);same=t[:,-1:].expand_as(t)
        m1,_,mask,_,_=net.encode(zz,qq,held,t,lang);m2,_,mask2,_,_=net.encode(zz,qq,held,same,lang)
        jac.extend((net.decode(m1,mask)-net.decode(m2,mask2)).abs().mean((1,2)).tolist())
    return dict(rank={k:rank(torch.cat(v)) for k,v in vectors.items()},whole_space_step_norm=stat(norms),revised_minus_emitted_bend=stat(switch),held_command_with_and_without_elapsed_time_plan_normalized_mae=stat(jac))

def main():
    torch.set_num_threads(2);rows=[r for r in assemble() if r[1]>=8];out=R/'ranks';out.mkdir(exist_ok=True)
    while True:
        for pt in sorted((R/'models').glob('*.pt')):
            name=pt.stem;dest=out/(name+'.json')
            if dest.exists() or not (R/'locks'/(name+'.json')).exists():continue
            d=torch.load(pt,map_location='cpu',weights_only=True);m=PhysicalActor(d['variant']).cuda().eval();m.load_state_dict(d['state'])
            doc=run(m,rows);write(dest,dict(weight=sha(pt),**doc));print(name,doc['rank']['turn']['entropy_rank'],flush=True)
        if len(list(out.glob('*.json')))==18:break
        time.sleep(15)
    (R/'rank.complete').touch()
if __name__=='__main__':main()
