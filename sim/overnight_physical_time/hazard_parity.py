"""Before deployment, compare the new clock driver and the unchanged decoder on source inputs."""
from pathlib import Path
import json,time
import numpy as np
import torch
from native_joint import uniform
from common_hazard import MODES,CANDIDATES,CommonHazard,conditional
from paths import PhysicalActor
from audit_time import write
from protocol_time import sha

@torch.inference_mode()
def main(root):
    while not (root/'common_hazards/locked').exists():time.sleep(20)
    data=json.loads((root/'data/multichunk/cache/manifest.json').read_text())['splits']['validation']
    with np.load(root/'inputs/text_clip.npz') as f:language=(f['tokens']*f['mask'][...,None]).sum(1)/f['mask'].sum(1)[:,None]
    reports={}
    for seed in (11,22,33):
        for mode in MODES:
            tag=f'{mode}_{seed}';p=root/'models'/(tag+'.pt');ck=torch.load(p,map_location='cpu',weights_only=True)
            actor=PhysicalActor(mode).cuda().eval();actor.load_state_dict(ck['state']);rates=conditional(ck['selected']['duration_weights']);reset_count=0;checks=0;commands=0
            for ep in [data[0],data[-1]]:
                with np.load(root/'data/encoder_v1c/features_all'/ep['file']) as f:z=f['trained'];q=f['state'];applied=f['actions']
                g=torch.tensor(language[ep['task']],device='cuda',dtype=torch.float32);case=dict(suite='validation_dry_run',task=ep['task'],init=ep['id'])
                ctl=CommonHazard(actor,g,case,'dynamic',ck['selected']['duration_weights']);launch=[];expected=[];spent=False;known_plan=None
                for t in range(min(len(z),72)):
                    phase=t%12;block=t//12
                    if phase==0:expected.append(t);spent=False
                    elif phase in CANDIDATES and not spent and (phase==10 or uniform(case,block,phase)<rates[CANDIDATES.index(phase)]):
                        expected.append(t);spent=True
                    if t:ctl.previous=applied[t-1].copy()
                    cmd,m=ctl.step(z[t].astype('f'),q[t],t)
                    if m is not None:
                        launch.append(t)
                        with torch.autocast('cuda',torch.bfloat16):
                            x=ctl.sensor();mem,e,pad,b,v=actor.encode(*x);known_plan=actor.native(actor.decode(mem,pad).float())[0].cpu().numpy()
                        assert torch.equal(mem,m) and np.array_equal(known_plan,ctl.plan);st=t;checks+=1
                    assert np.array_equal(cmd,known_plan[t-st]);commands+=1
                assert launch==expected;reset_count+=1
            reports[tag]=dict(checkpoint=sha(p),source_episodes=reset_count,exact_motor_queries=checks,exact_ordered_commands=commands,all_cut_times_match_independent_chronological_draws=True)
    write(root/'common_hazards/parity.json',reports)
if __name__=='__main__':main(Path(__import__('sys').argv[1]))
