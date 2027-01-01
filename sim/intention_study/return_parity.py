"""Check native deterministic controls and sampled-token score calculus using real source data."""
import json
from pathlib import Path
import numpy as np
import torch
from model import IntentMotor,Policy
from return_policy import Issuer,ReturnPolicy
from return_protocol import H,write


def run(root):
    torch.set_num_threads(1)
    ck=root/'models/intention_11_300.pt'
    prior=IntentMotor.load(ck,'cpu');frozen=Issuer(prior)
    design=json.loads((root/'inputs/design.json').read_text())['splits']['train']
    samples=sorted(design,key=lambda r:r['id'])[:6]
    arms=[];tokens=[];decisions=0;n=0
    for r in samples:
        with np.load(root/'features'/f"ep{r['id']}.npz",allow_pickle=False) as z:h=z['h']
        old=Policy(prior,'cpu','fixed');new=ReturnPolicy(prior,frozen,'cpu')
        for t,row in enumerate(h):
            old_a,old_log=old.step_base(torch.from_numpy(row),t)
            new_a,new_log=new.step_base(torch.from_numpy(row),t)
            assert old_log['start']==new_log['start'] and old_log['age']==new_log['age']
            assert old_a[6]==new_a[6]
            arms.append(float(np.max(np.abs(old_a-new_a))));tokens.append(float(np.max(np.abs(old_log['token']-new_log['token']))))
            n+=1;decisions+=int(new_log['start'])
    assert max(arms)<1e-4 and max(tokens)<1e-4
    write(root/'return/initial_parity.json',dict(source_demo_ids=[r['id'] for r in samples],ticks=n,queries=decisions,
            max_native_action_error=max(arms),max_token_error=max(tokens),all_gripper_choices_exact=True,all_query_times_exact=True),True)


if __name__=='__main__':run(H)
