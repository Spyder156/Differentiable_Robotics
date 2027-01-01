"""CPU replay of issued proposals and applied actions conditional on recorded causal embeddings."""
import json
import time
from pathlib import Path

import numpy as np
import torch

from native_mirror import save,sha
from native_roster import H
from model import IntentMotor
from direct_motor import DirectPolicy
from no_prior_motor import NoPriorPolicy
from return_policy import ReturnPolicy
try:
    from pixel_actor import PixelPolicy
except ImportError:
    from sim.fair_motion_models.model import PixelPolicy


def read(p):
    return json.loads(p.read_text())


def load(job):
    study=job['study']
    if study=='warm':
        path=H.parent/'fair_motion/models/fixed_11_9600.pt'
        policy=PixelPolicy.load(path,'cpu')
        model=policy.model
    elif study=='return':
        path=H/job['model_path']
        model=ReturnPolicy.load(path,'cpu').model
    elif study=='direct':
        step=read(H/'direct/selected.json')['common_budget']
        path=H/'direct'/f"{job['kind']}_11_{step}.pt"
        model=DirectPolicy.load(path,'cpu',job['kind']).model
    elif study=='no_prior':
        path=H/'no_prior/models'/f"{job['condition']}_{job['seed']}_1800.pt"
        model=NoPriorPolicy.load(path,'cpu').model
    else:
        path=H/job['model_path'] if 'model_path' in job else H/'models'/f"{job['kind']}_{job['seed']}_{job['budget']}.pt"
        model=IntentMotor.load(path,'cpu',job['kind'])
    return model,sha(path)


@torch.inference_mode()
def check(path,job,model,weight_hash):
    with np.load(path,allow_pickle=False) as x:
        assert weight_hash==str(x['checkpoint'])
        tick=np.arange(int(x['steps']));cuts=x['launch'];updates=x['update_ticks']
        idx=np.searchsorted(updates,tick,side='right')-1
        launch_index=np.searchsorted(cuts,updates,side='right')-1
        token=x['tokens'][launch_index].copy()
        at=int(x['override_tick'])
        if at in updates:token[updates==at]=x['override_token'][0]
        token=torch.tensor(token);age=torch.tensor(x['age'],dtype=torch.long)
        state=torch.tensor(x['observed']);u=state[updates]
        if job['study']=='warm':
            plans=model.forecasts(token)
            proposed=model.native(plans)
            applied=proposed[idx,age]
        elif job['study']=='direct':
            plans=model.direct(token[:,None,:],u[:,None,:],torch.arange(20))
            xnow=u[idx] if job['kind']=='command' else state
            applied=model.native(model.direct(token[idx],xnow,age))
            proposed=model.native(plans)
        else:
            plans=model.proposal_from_token(token)
            applied=model.native(model.execute(token[idx],state,age,plans[idx],kind=job['kind']))
            proposed=model.native(plans)
        dplan=np.abs(proposed.numpy()-x['plans'])
        da=np.abs(applied.numpy()-x['requested'])
        return dict(steps=len(tick),issued_or_replaced=len(updates),
                    max_arm_discrepancy=float(da[:,:6].max()),max_proposal_arm_discrepancy=float(dplan[:,:,:6].max()),
                    different_jaw=int((da[:,6]>0).sum()),different_forecast_jaw=int((dplan[:,:,6]>0).sum()),
                    arm_components_over_1e_minus5=int((da[:,:6]>1e-5).sum()),weight_sha256=weight_hash)


def main():
    torch.set_num_threads(1)
    n=H/'native';out=n/'decoder_verification';variants=[]
    for manifest in ('panels.json','secondary.json','return_panels.json','supplement.json','no_prior/roster.json','no_prior_confirmation/roster.json'):
        variants+=read(n/manifest)['variants']
    actors={};by_tag={}
    while True:
        for job in variants:
            tag=job['tag'];cache=by_tag.setdefault(tag,{})
            for path in sorted((n/'audit'/tag).glob('*.json')):
                key=path.stem
                if key in cache:continue
                dest=out/tag/(key+'.json')
                if dest.exists():cache[key]=read(dest);continue
                if tag not in actors:actors[tag]=load(job)
                row=check(n/'trials'/tag/(key+'.npz'),job,*actors[tag])
                row['trajectory_sha256']=read(path)['file_sha256']
                save(dest,row);cache[key]=row
        if all(len(by_tag[v['tag']])==len(v['cases']) for v in variants):
            rows=[r for group in by_tag.values() for r in group.values()]
            summaries=dict(trajectories=len(rows),controls=sum(r['steps'] for r in rows),
                max_arm_discrepancy=max(r['max_arm_discrepancy'] for r in rows),
                max_proposal_arm_discrepancy=max(r['max_proposal_arm_discrepancy'] for r in rows),
                different_jaw=sum(r['different_jaw'] for r in rows),different_forecast_jaw=sum(r['different_forecast_jaw'] for r in rows),
                arm_components_over_1e_minus5=sum(r['arm_components_over_1e_minus5'] for r in rows),
                audit_scope='All requested continuous commands and discrete gripper decisions and all issued proposals were recalculated on CPU using the checkpoint bytes, actually active intention, measured plan age and saved pre-action mixed state. GPU/CPU numeric differences are retained. Original predecision high-resolution camera hashes and physical applied commands are separately archived.')
            save(out/'verified.json',summaries);return
        time.sleep(15)

if __name__=='__main__':
    main()
