"""Stress frozen controllers on genuine alternate sampling grids of the same observations."""
from pathlib import Path
import json,time
import numpy as np
import torch
from audit_time import R,stat,write
from paths import PhysicalActor
from protocol_time import sha

GRIDS={'native20':list(range(-9,1)), 'sample10':list(range(-18,1,2)),
       'irregular':[-17,-16,-13,-12,-9,-8,-5,-4,-1,0]}
def histories():
    out=[]
    with np.load(R/'inputs/text_clip.npz') as f:
        langs=(f['tokens']*f['mask'][...,None]).sum(1)/f['mask'].sum(1)[:,None]
    for p in sorted((R/'legacy_tapes/native/fixed_11_fixed').glob('*.npz')):
        with np.load(p) as f:
            z=f['z'];q=f['q'];prev=np.concatenate([np.zeros((1,7),'f'),f['a'][:-1]]);lang=langs[int(f['task_index'])].astype('f')
            for t in (24,48,96,144):
                if t>=len(z):continue
                sl=slice(t-18,t+1)
                out.append((z[sl],q[sl],prev[sl],np.arange(t-18,t+1,dtype='f')*.05,lang))
    return out

@torch.inference_mode()
def evaluate(model,rows):
    out={};alias_max=0.
    for ix in range(0,len(rows),32):
        batch=rows[ix:ix+32]
        Z,Q,U,T,L=[torch.as_tensor(np.stack(data),device='cuda').float() for data in zip(*batch)]
        values={}
        for name,grid in GRIDS.items():
            ids=torch.tensor(grid,device='cuda')+18
            x,q,a,s=[arr[:,ids] for arr in (Z,Q,U,T)]
            variants={name:(x,q,a,s)}
            if name=='irregular':
                nominal=s[:,-1:]+.1*torch.arange(-9,1,device='cuda')
                variants['irregular_claim_uniform']=(x,q,a,nominal)
                aliases=[0,1,2,2,3,4,5,6,7,7,8,9]
                variants['irregular_insert_alias']=tuple(v[:,aliases] for v in (x,q,a,s))
            for k,items in variants.items():
                m,e,p,bend,valid=model.encode(*items,L)
                plan=model.native(model.decode(m,p)).float()
                values[k]=(plan,bend,model.clock(m,bend,valid).sigmoid())
        for tag,aa,bb in [('remove_alternate_observations','native20','sample10'),('nonuniform_vs_uniform_sampling','irregular','sample10'),
                ('same_observations_wrong_times','irregular','irregular_claim_uniform'),('repeat_two_irregular_timestamps','irregular','irregular_insert_alias')]:
            ap,ab,ah=values[aa];bp,bbend,bh=values[bb]
            stats={'native_arm_mae':(ap[...,:6]-bp[...,:6]).abs().mean((1,2)),
                   'jaw_disagreement':((ap[...,6]>0)!=(bp[...,6]>0)).float().mean(1),
                   'abs_full_bend_difference':(ab-bbend).abs(),'abs_hazard_difference':(ah-bh).abs()}
            for n,v in stats.items():out.setdefault(tag+'/'+n,[]).extend(v.tolist())
            if tag=='repeat_two_irregular_timestamps':alias_max=max(alias_max,float((ap-bp).abs().max()))
    return {'metrics':{k:stat(v) for k,v in out.items()},'repeat_alias_max_all_native_actions':alias_max,
            'native_ticks_from_endpoint':GRIDS,'source':'80 common held-out native fixed-policy tapes; every supported endpoint at 24, 48, 96, 144 ticks. Each history has ten observed samples; original revised clocks use newest eight. Real seconds throughout except the named counterfactual. Removing or resampling true observations can legitimately change a plan.'}

def main():
    torch.set_num_threads(1);rows=histories();out=R/'cadence';out.mkdir(exist_ok=True)
    while len(list(out.glob('*.json')))<18:
        for p in sorted((R/'models').glob('*.pt')):
            dst=out/(p.stem+'.json')
            if dst.exists() or not (R/'locks'/(p.stem+'.json')).is_file():continue
            d=torch.load(p,map_location='cpu',weights_only=True);net=PhysicalActor(d['variant']).cuda().eval();net.load_state_dict(d['state'])
            v=evaluate(net,rows);write(dst,{'weight':sha(p),'n':len(rows),**v});print(p.stem,v['repeat_alias_max_all_native_actions'],flush=True)
        if len(list(out.glob('*.json')))<18:time.sleep(30)
    (R/'cadence.complete').touch()
if __name__=='__main__':main()
