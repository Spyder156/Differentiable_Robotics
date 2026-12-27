"""Paired success and query-budget accounting on all prespecified initial states."""
import argparse
import json
from pathlib import Path
import numpy as np


def report(root):
    plan=json.loads((root/'protocol.json').read_text());rows=[]
    for case in plan['natural']:
        key="{suite}_t{task:02}_i{init:02}".format(**case)
        row=dict(**case,key=key);initial=set();camera=set()
        for mode in plan['modes']:
            with np.load(root/'natural'/(key+'_'+mode+'.npz')) as f:
                initial.add(str(f['digest']));camera.add(str(f['camera']))
                steps=int(f['steps']);cuts=f['cuts'];span=f['chosen']
                if mode in ('budget_geo','fixed8'):
                    for start in range(0,steps-15,16):
                        assert ((cuts>=start)&(cuts<start+16)).sum()==2
                assert np.all(np.diff(cuts)==span[:-1])
                row[mode]=dict(success=int(f['success']),calls=len(cuts),steps=steps,active_mean=steps/len(cuts),
                               simulated_action_ms=1000*float(f['sim_sec'])/steps)
        if len(initial)!=1 or len(camera)!=1:raise ValueError(f'Unmatched physical start {key}')
        rows.append(row)
    groups={};rng=np.random.default_rng(379)
    for g,selected in [('all',rows),('standard',[r for r in rows if r['suite']!='90']),('libero90',[r for r in rows if r['suite']=='90'])]:
        tasks=sorted({(r['suite'],r['task']) for r in selected});ix=rng.integers(len(tasks),size=(16000,len(tasks)))
        group={'n':len(selected),'tasks':len(tasks),'outcomes':{},'contrasts':{}}
        for m in plan['modes']:
            vs=[r[m] for r in selected]
            group['outcomes'][m]=dict(solves=sum(v['success'] for v in vs),calls=sum(v['calls'] for v in vs),steps=sum(v['steps'] for v in vs))
        for a,b in [('geo','cadence'),('geo','draw'),('budget_geo','fixed8'),('geo','fixed8')]:
            diff=np.asarray([r[a]['success']-r[b]['success'] for r in selected])
            per=[diff[[(r['suite'],r['task'])==task for r in selected]].mean() for task in tasks]
            group['contrasts'][a+'_minus_'+b]=dict(a_only=int((diff>0).sum()),b_only=int((diff<0).sum()),mean=float(diff.mean()),
                                                    task_cluster_interval=np.quantile(np.asarray(per)[ix].mean(1),[.025,.975]).tolist())
        groups[g]=group
    tmp=root/'natural_report.part';tmp.write_text(json.dumps(dict(groups=groups,rows=rows),indent=2));tmp.replace(root/'natural_report.json')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);report(p.parse_args().root)
