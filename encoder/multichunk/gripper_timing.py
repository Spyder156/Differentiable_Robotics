"""Relate frozen launch times to expert gripper-command changes on complete held-out demos."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np


def episode_stats(row,condition,actions):
    n=len(actions);durations=np.array(row['arms'][condition]['durations']);bound=np.r_[0,np.cumsum(durations)[:-1]];launch=np.zeros(n,bool);launch[bound]=True
    switches=np.flatnonzero((actions[1:,6]>0)!=(actions[:-1,6]>0))+1
    switches=switches[(switches>=5)&(switches<n-5)]
    if not len(switches):return None
    t=np.arange(5,n-5);before=launch[t]|launch[t-1]|launch[t-2];after=launch[t+1]|launch[t+2];near=before|after
    length=np.repeat(durations,durations);idx=switches-5
    return dict(task=row['task'],events=len(idx),frames=n,pre=int(before[idx].sum()),after=int(after[idx].sum()),near=int(near[idx].sum()),pre_null=len(idx)*before.mean(),near_null=len(idx)*near.mean(),span=int(length[switches].sum()),span_null=len(idx)*length[t].mean(),closed=int((actions[switches,6]>0).sum()))


def reduce(rows):
    n=sum(r['events'] for r in rows)
    return {k:sum(r[k] for r in rows)/n for k in ('pre','after','near','pre_null','near_null','span','span_null')}


def main(root):
    manifest=json.loads((root/'cache/manifest.json').read_text())['splits']['unseen'];actions={}
    for r in manifest:
        with np.load(root/'cache/episodes'/r['file']) as z:actions[r['id']]=z['a']
    methods=[('models','fixed','native'),('models','geometry','native'),('models','geometry','quota40'),('models','free','quota40'),('inertia_models','geometry','quota40'),('inertia_models','free','quota40'),('inertia_models','geometry','masked_quota40')];summary={};task_values={}
    for folder,mode,condition in methods:
        name=f'{folder}_{mode}_{condition}';est=[];per_task=[]
        for seed in (11,22,33):
            rows=json.loads((root/'offline'/folder/f'{mode}_s{seed}.json').read_text())['unseen'];stats=[episode_stats(r,condition,actions[r['episode']]) for r in rows];stats=[r for r in stats if r is not None]
            tasks=sorted({r['task'] for r in stats});per_task.append([reduce([r for r in stats if r['task']==t]) for t in tasks]);est.append(reduce(stats))
        summary[name]={k:float(np.mean([v[k] for v in est])) for k in est[0]};summary[name].update(episodes=len(stats),events=sum(r['events'] for r in stats),close_commands=sum(r['closed'] for r in stats))
        task_values[name]={m:np.array([[r[m] for r in seed] for seed in per_task]).mean(0) for m in est[0]}
    compare={};rng=np.random.default_rng(27001)
    for a,b in [(methods[2],methods[0]),(methods[2],methods[3]),(methods[4],methods[5]),(methods[4],methods[6])]:
        ka='_'.join(a);kb='_'.join(b);key=ka+'_minus_'+kb;compare[key]={}
        for col in ('pre','near','span'):
            d=task_values[ka][col]-task_values[kb][col];boot=d[rng.integers(len(d),size=(10000,len(d)))].mean(1);compare[key][col]=dict(mean=float(d.mean()),task_cluster95=np.percentile(boot,[2.5,97.5]).tolist())
    (root/'gripper_timing.json').write_text(json.dumps(dict(method='Exploratory. Included switches strictly in demo interior [5,n-5), full task-held-out dataset. Pre means a launch at t−2 through t; after means t+1 or t+2. Null rates average the same schedule over every eligible tick in each episode and weight by its number of switches. Gripper command changes are not contact labels.',summary=summary,paired=compare),indent=2));print(summary,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);main(p.parse_args().root)
