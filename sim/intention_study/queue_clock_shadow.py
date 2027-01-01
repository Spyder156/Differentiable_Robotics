"""Replay the original command policy on every actually measured held input and calendar."""
import json
import time
import numpy as np
import torch
from model import Policy
from queue_clock_run import Q,init,read
from return_protocol import write
from return_train import sha


@torch.inference_mode()
def main():
    reg,motor,frozen=init()
    assert len(reg['held'])==44
    out=Q/'exact_replay';out.mkdir(exist_ok=True)
    while True:
        for group in sorted((Q/'held').glob('*/verified.json')):
            done=out/(group.parent.name+'.json')
            if done.exists():continue
            rows=[]
            for rel,digest in read(group)['files'].items():
                p=Q/rel;assert sha(p)==digest
                with np.load(p) as x:
                    actions=x['a'];cuts=x['launch'];opens=set(cuts.tolist());features=torch.tensor(x['base_native'],device='cuda')
                    issued=x['plans'];tokens=x['token'];assert len(features)==len(actions)
                    expected=Policy(motor,'cuda','fixed');unequal=plan_diff=token_diff=0;max_error=0.;j=0
                    for tick,h in enumerate(features):
                        a,log=expected.step_base(h,tick,force_start=tick in opens)
                        unequal+=int(np.any(a!=actions[tick]));max_error=max(max_error,float(abs(a-actions[tick]).max()))
                        if log['start']:
                            token_diff+=int(np.any(log['token']!=tokens[j]));plan_diff+=int(np.any(log['plan']!=issued[j]));j+=1
                    assert j==len(cuts)
                    rows.append(dict(id=p.stem,source_sha=digest,controls=len(actions),queries=len(cuts),any_changed_action=unequal,any_changed_plan=plan_diff,any_changed_token=token_diff,max_action_error=max_error))
            write(done,dict(physics_sha=sha(group),motor=frozen,rows=rows),True)
        completed=sorted(out.glob('*.json'))
        if len(completed)==10:
            rows=[r for p in completed for r in read(p)['rows']]
            write(Q/'exact_replay_complete.json',dict(groups=10,cases=len(rows),controls=sum(r['controls'] for r in rows),queries=sum(r['queries'] for r in rows),
                  unequal_commands=sum(r['any_changed_action'] for r in rows),unequal_tokens=sum(r['any_changed_token'] for r in rows),unequal_plans=sum(r['any_changed_plan'] for r in rows),
                  max_discrepancy=max(r['max_action_error'] for r in rows),files={p.name:sha(p) for p in completed},
                  procedure='Offline original GPU Policy.step_base on every actual pre-action frozen observer vector. Uses exactly that same physical run’s realized launch booleans. Its shadow calculation is outside all simulator, policy and planner budgets.'),True)
            return
        time.sleep(12)


if __name__=='__main__':main()
