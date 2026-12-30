"""Describe what the two physically executed plans changed after an exactly matched decision."""
import argparse
import json
from pathlib import Path
import numpy as np
from protocol import ROOT,digest,record


def event(z,ft):
    indices=z['target_indices'].astype(int)
    if not len(indices):return None
    grasp=z['grasp'][:,indices];rise=z['rise'][:,indices]
    held=grasp&(rise>=.025)
    return dict(any_goal_object_held_at_fork=bool(grasp[ft].any()),already_held_lift=bool(held[:ft+1].any()),
                new_held_lift=bool(held[ft+1:].any()),goal_entities=len(indices))


def scan(directory):
    enrolled=json.loads((directory/'cases.json').read_text())
    phase='source' if 'source' in directory.parts else 'heldout'
    root=next(x for x in [directory,*directory.parents] if x.name==phase)
    rows=[]
    for r in enrolled:
        if not r['eligible']:continue
        filenames=[root/'branches'/(r['id']+'_'+k+'.npz') for k in ('now','wait')]
        with np.load(filenames[0]) as a,np.load(filenames[1]) as b:
            ft=r['fork'];stop=min(r['later'],int(a['steps']),int(b['steps']))
            diff=a['a'][ft:stop]-b['a'][ft:stop]
            assert len(diff)>0
            ix=min(ft+4,len(a['q'])-1,len(b['q'])-1)
            e1,e2=event(a,ft),event(b,ft)
            assert e1 is None and e2 is None or e1['any_goal_object_held_at_fork']==e2['any_goal_object_held_at_fork']
            rows.append(dict(id=r['id'],split=r['split'],suite=r['suite'],stratum=r['stratum'],goals=r['goals'],fork=ft,lag=stop-ft,
                arm_mae=float(np.abs(diff[:,:6]).mean()),arm_max=float(np.abs(diff[:,:6]).max()),jaw_changed=bool(np.any(diff[:,6]!=0)),
                first_exact=bool(np.all(diff[0]==0)),all_exact=bool(np.all(diff==0)),response_lag=ix-ft,
                hand_separation_mm=float(1000*np.linalg.norm(a['q'][ix,:3]-b['q'][ix,:3])),
                event=[e1,e2]))
    groups={}
    subsets={'all':rows,'both_goal':[r for r in rows if r['goals']==[1,1]],'neither_goal':[r for r in rows if r['goals']==[0,0]],
             'earlier_only':[r for r in rows if r['goals']==[1,0]],'later_only':[r for r in rows if r['goals']==[0,1]],
             'no_jaw_change':[r for r in rows if not r['jaw_changed']],'jaw_change':[r for r in rows if r['jaw_changed']]}
    for key,rs in subsets.items():
        if not rs:continue
        entities=[r for r in rs if r['event'][0] is not None]
        groups[key]=dict(n=len(rs),distinct_goals=sum(r['goals'][0]!=r['goals'][1] for r in rs),
            jaw_diff=sum(r['jaw_changed'] for r in rs),all_controls_same_to_late=sum(r['all_exact'] for r in rs),mean_arm_mae=float(np.mean([r['arm_mae'] for r in rs])),
            median_hand_separation_mm=float(np.median([r['hand_separation_mm'] for r in rs])),
            entity_available=len(entities),already_bilateral_at_fork=sum(r['event'][0]['any_goal_object_held_at_fork'] for r in entities),
            postfork_goal_entity_held_25mm=[sum(r['event'][j]['new_held_lift'] for r in entities) for j in (0,1)])
    record(directory/'mechanism.json',dict(source=digest(directory/'cases.json'),strict=len(rows),summary=groups,rows=rows,
        meaning='Post-fork bilateral grip and at least 25mm rise of any instrumented goal entity. Goal entities can include articulated or destination objects. These are unactionable post-hoc physical diagnostics, not supervision. Arm-command MAE uses native normalized six-axis commands.'))
    return groups

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);args=p.parse_args()
    print(json.dumps(scan(args.directory)['all'],indent=2))
