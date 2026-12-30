"""Audit on-policy source coverage and renewal costs across the two motor exposures."""
from collections import Counter
import json
import numpy as np

from grade import interval
from mature_protocol import MATURE
from protocol import ROOT,digest,record


def study(directory):
    verified=directory/'release/verified.json'
    rows=json.loads((directory/'release/cases.json').read_text())
    eligible=Counter(r['scene'] for r in rows if r['eligible'])
    common={r['id']:r for r in rows if eligible[r['scene']]==2}
    source={}
    for donor in ('direct','turn'):
        before_steps=0;before_plans=0;after_calls=[0,0];after_steps=[0,0];all_calls=[0,0];all_steps=[0,0]
        for r in rows:
            if r['donor']!=donor:continue
            for j,arm in enumerate(('now','wait')):
                with np.load(directory/'branches'/(r['id']+'_'+arm+'.npz')) as z:
                    fork=int(z['fork']);n=len(z['a']);calls=z['launch']
                    cease=n if fork<0 else fork
                    if j==0:
                        before_steps+=cease;before_plans+=int((calls<cease).sum())
                    after_calls[j]+=int((calls>=cease).sum());after_steps[j]+=n-cease
                    all_calls[j]+=len(calls);all_steps[j]+=n
        source[donor]=dict(pre_fork_controls=before_steps,pre_fork_plans=before_plans,pre_fork_plans_per100=100*before_plans/max(1,before_steps),
                      post_fork_plans=after_calls,post_fork_controls=after_steps,total_plans=all_calls,total_controls=all_steps)
    return common,dict(global_receipt=digest(verified),enrolled=len(rows),balanced_support=len(common),physical_cost=source)


def run():
    mid,baseline=study(ROOT/'onpolicy')
    late,mature=study(MATURE/'source')
    shared=sorted(mid.keys() & late.keys());instruction=[];changes=[];discordances=[]
    for i in shared:
        a=mid[i];b=late[i]
        assert (a['scene'],a['donor'],a['stratum'],a['split'])==(b['scene'],b['donor'],b['stratum'],b['split'])
        instruction.append(a['suite']+'/'+str(a['task']))
        x=int(a['goals'][0]!=a['goals'][1]);y=int(b['goals'][0]!=b['goals'][1])
        changes.append(y-x);discordances.append([x,y])
    comparison=dict(shared_requested_sources=len(shared),opposite_goal_counts=np.sum(discordances,axis=0).tolist() if shared else [0,0],
          lower_to_higher=sum(v==1 for v in changes),higher_to_lower=sum(v==-1 for v in changes),
          difference_pp=100*float(np.mean(changes)) if shared else None,paired_interval_pp=interval(np.asarray(changes),instruction),
          interpretation='Same assigned initial scene, admission type and donor kind. Both observer initialization and motor exposure changed, and each sampled its own true autonomous trajectory. These paired rates compare two complete systems; they do not isolate a motor-only causal effect.')
    record(MATURE/'source_comparison.json',dict(middle=baseline,mature=mature,matching=comparison))


if __name__=='__main__':
    run()
