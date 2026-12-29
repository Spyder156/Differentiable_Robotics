"""Reconstruct privileged motor action, pre-fork acquisition, and all 270 real outcomes."""
from collections import Counter
import argparse
from pathlib import Path
import os
import numpy as np
from common import digest, paired, read, save

ARMS = ('carry','early_retry','late_retry')
STAGES = ['no contact','contact','bilateral grasp','held lift']
MODEL = ('angle_true','direct_true','angle_intact','magnitude_true')


def branch_paths(base, r):
    key=r['id']
    if r['mode'] in ('slick','slip'):
        return [base/'recovery_surprise/test/branches'/f'{key}_{arm}.npz' for arm in ARMS]
    return [base/'recovery_early/test/branches'/f'{key}_carry.npz',
            base/'recovery_early/test/branches'/f'{key}_decision.npz',
            base/'recovery_timing/test/branches'/f'{key}_late_retry.npz']


def inspect(z):
    target=int(z['truth_target'])
    objects=z['truth_objects']
    grasp=z['truth_grasp'][:,target]
    rise=z['truth_positions'][:,target,2]-z['truth_z0'][target]
    held=grasp & (rise>=.025)
    touch=z['truth_touch'][:,target].any(axis=1)
    states=np.where(held,3,np.where(grasp,2,touch.astype(int)))
    ticks=np.zeros(4,dtype=int)
    for k in range(1,4):
        ix=np.where(states>=k)[0]
        ticks[k]=int(ix[0]) if len(ix) else -1
    return states, dict(goal=bool(z['goal']),steps=len(z['actions']),target=str(objects[target]),
                        best=int(states.max()),when_first=ticks.tolist(),last_state=int(states[-1]),
                        clauses=z['truth_clauses'][-1].astype(int).tolist(),
                        peak_held_rise_mm=float(max(0,rise[grasp].max())*1000) if grasp.any() else 0.,
                        held_ticks=int(held.sum()), wrong_held_objects=[str(objects[j]) for j in range(len(objects)) if j!=target and np.any(z['truth_grasp'][:,j] & (z['truth_positions'][:,j,2]-z['truth_z0'][j]>=.025))],
                        position_delta_mm=None if np.isnan(z['correction_xy']).any() else (z['correction_xy']*1000).tolist())


def summary(rows, arm):
    a=[r['arms'][arm]['goal'] for r in rows]; b=[r['arms']['carry']['goal'] for r in rows]
    p=paired(a,b,[r['task'] for r in rows])
    if not p:return None
    p['held_lifts']=[sum(r['arms'][key]['best']==3 for r in rows) for key in (arm,'carry')]
    p['paired_lifts']=paired([r['arms'][arm]['best']==3 for r in rows],
                             [r['arms']['carry']['best']==3 for r in rows],[r['task'] for r in rows])
    for category,rule in [('rescues',lambda a,b:a and not b),('spoils',lambda a,b:b and not a)]:
        n=[r for r in rows if rule(r['arms'][arm]['goal'],r['arms']['carry']['goal'])]
        p[category+'_by_carry_then_retry_best']={f'{STAGES[x]} → {STAGES[y]}':v for (x,y),v in
            sorted(Counter((r['arms']['carry']['best'],r['arms'][arm]['best']) for r in n).items())}
        p[category+'_ids']=[r['id'] for r in n]
    return p


def run(study,out):
    base=study/'encoder_ablation'
    root=base/'recovery_surprise'
    records=read(root/'case_records.json')
    assert len(records)==90
    digests={base/name:value for name,value in read(base/'recovery_timing/verified_native_digests.json').items()}
    digests.update({root/name:value for name,value in read(root/'verified_native_digests.json').items()})
    assert len(digests)==270
    original_movies=root/'reader'
    dest=out/'reader/historical'
    dest.mkdir(exist_ok=True,parents=True)
    result=[]
    for r in records:
        paths=branch_paths(base,r)
        row=dict(id=r['id'],task=r['task_name'],instruction=r['instruction'],init=r['init'],mode=r['mode'],heldout=r['heldout'],
                 early=r['t_early'],late=r['t_late'],choices=r['choices'],arms={},histories={})
        baseline=None
        for arm,path in zip(ARMS,paths):
            assert digest(path)==digests[path]
            with np.load(path) as z:
                states,details=inspect(z)
                assert details['goal']==r['outcomes'][arm]
                assert int(z['started'])=={'carry':-1,'early_retry':row['early'],'late_retry':row['late']}[arm]
                start=str(z['initial'])
                if arm=='carry':
                    baseline={k:z[k] for k in ('q','actions','truth_positions','truth_grasp','truth_clauses','truth_touch','frames','rgb','wrist')}
                    row['start']=start
                    for t,key in ((row['early'],'early_retry'),(row['late'],'late_retry')):
                        row['histories'][key]=dict(current=int(states[t]),best=int(states[:t+1].max()),ever_held=bool(np.any(states[:t+1]==3)),held_now=bool(states[t]==3))
                else:
                    t=int(z['started'])
                    assert row['start']==start and np.array_equal(baseline['actions'][:t],z['actions'][:t])
                    for field in ('q','truth_positions','truth_grasp','truth_touch','truth_clauses'):
                        assert np.array_equal(baseline[field][:t+1],z[field][:t+1])
                    a=baseline['frames']<=t;b=z['frames']<=t
                    for field in ('frames','rgb','wrist'):
                        assert np.array_equal(baseline[field][a],z[field][b])
                    details['state_at_requery']=int(states[t])
                    details['next32_peak']=int(states[t:t+33].max())
                    # The recovery primitive fixes gripper open during the retraction and initial realignment.
                    n=min(32,len(z['actions'])-t)
                    assert np.all(z['actions'][t:t+n,6]==-1.)
                sample=r['movies'][arm]
                m={k:sample[k] for k in ('ticks','h','w')}
                assert m['ticks']==z['frames'].tolist()
                for cam in ('rgb','wrist'):
                    src=original_movies/sample[cam];dst=dest/src.name
                    assert src.exists()
                    if not dst.exists():os.link(src,dst)
                    m[cam]='historical/'+dst.name
                q=z['q'];a=z['actions'];h=z['truth_positions'][:,int(z['truth_target']),2]-z['truth_z0'][int(z['truth_target'])]
                m.update(grip=q[:,6:].round(6).tolist(),applied_grip=np.sign(a[:,6]).astype(int).tolist(),
                         stage=states.astype(int).tolist(),height_mm=np.round(h*1000,1).tolist())
                details['film']=m;row['arms'][arm]=details
        result.append(row)
    sets={'all':result,'three instruction holdouts':[r for r in result if r['heldout']],
          'six represented instructions':[r for r in result if not r['heldout']]}
    sets.update({str(t):[r for r in result if r['task']==t] for t in sorted({r['task'] for r in result})})
    sets.update({t:[r for r in result if r['mode']==t] for t in sorted({r['mode'] for r in result})})
    summaries={s:{arm:summary(rs,arm) for arm in ARMS[1:]} for s,rs in sets.items()}
    conditioned={arm:{label:summary([r for r in result if r['histories'][arm]['current']==i],arm)
                      for i,label in enumerate(STAGES)} for arm in ARMS[1:]}
    gates={}
    for name in MODEL:
        used=[r['choices'][name] for r in result]
        steps=[r['arms'][a]['steps'] for a,r in zip(used,result)]
        goals=[r['arms'][a]['goal'] for a,r in zip(used,result)]
        gates[name]=dict(actions=dict(Counter(used)),total_controls=sum(steps),vs_carry=paired(goals,[r['arms']['carry']['goal'] for r in result],[r['task'] for r in result]),
                         vs_always_early=paired(goals,[r['arms']['early_retry']['goal'] for r in result],[r['task'] for r in result]))
    oracle=sum(any(a['goal'] for a in r['arms'].values()) for r in result)
    by_fit=read(root/'independent_scores.json')['groups']['all']['models']
    for name,x in gates.items():assert x['vs_carry']['a']==by_fit[name]['goals']
    analysis=dict(histories=len(result),native_paths=len(digests),unique_tasks=len({r['task'] for r in result}),oracle=oracle,
                  common_prefix_action_count=sum(r['early']+r['late'] for r in result),native_actions=sum(a['steps'] for r in result for a in r['arms'].values()),
                  sources={str(p.relative_to(study)):digest(p) for p in (root/'case_records.json',root/'verified_native_digests.json',base/'recovery_timing/verified_native_digests.json')},
                  stages=STAGES,groups=summaries,fork_state=conditioned,gates=gates)
    save(out/'analysis/historical.json',analysis)
    save(out/'analysis/historical_cases.json',result)
    print({a:{k:summaries['all'][a][k] for k in ['a','b','rescued','spoiled','cluster_ci_points','held_lifts','rescues_by_carry_then_retry_best','spoils_by_carry_then_retry_best']} for a in ARMS[1:]})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('overnight',type=Path);p.add_argument('out',type=Path);a=p.parse_args();run(a.overnight,a.out)
