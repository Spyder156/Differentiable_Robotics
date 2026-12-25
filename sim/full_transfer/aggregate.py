"""Aggregate all unique novel instructions over matched whole waves, with paired uncertainty."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import numpy as np


def read(path):
    return json.loads(path.read_text())


def write(path,obj):
    encoded=json.dumps(obj,indent=2)
    if path.is_file() and path.read_text()==encoded:return
    temp=path.with_suffix('.part');temp.write_text(encoded);temp.replace(path)


def aggregate(study):
    roots=[study/'unseen_instructions',study/'full_transfer']
    if not all((r/'protocol.json').exists() and (r/'outcomes.json').exists() for r in roots):return
    protos=[read(r/'protocol.json') for r in roots]
    waves=set.intersection(*(set(read(r/'outcomes.json')['complete_starts']) for r in roots))
    if not waves:return
    rows=[]
    modes=['geometry','free','fixed8']
    for root,p in zip(roots,protos):
        lookup={r['task']:r for r in p['instructions']}
        for x in p['native_panel']:
            if x['init'] not in waves:continue
            t=x['task'];i=x['init'];row=dict(worker=root.name,task=t,init=i,instruction=lookup[t]['instruction'],scene=lookup[t]['scene'])
            for m in modes:
                with np.load(root/'native'/f't{t:02d}_i{i:02d}_{m}.npz') as z:
                    row[m]=dict(success=int(z['success']),steps=int(z['steps']),calls=len(z['cuts']))
            rows.append(row)
    tasks={r['instruction'] for r in rows};scenes={r['scene'] for r in rows}
    if len(tasks)!=72 or len(rows)!=72*len(waves):raise ValueError('Incomplete combined instruction cohort')
    arms={m:{k:sum(r[m][k] for r in rows) for k in ('success','steps','calls')} for m in modes}
    def interval(cells):
        vals=list(cells.values());tot=np.array([sum(v) for v in vals]);n=np.array([len(v) for v in vals])
        picks=np.random.default_rng(251225).integers(0,len(n),(16000,len(n)))
        return np.quantile(tot[picks].sum(1)/n[picks].sum(1),[.025,.975]).tolist()
    def contrast(control,what):
        by_task=defaultdict(list);by_scene=defaultdict(list);diff=[]
        for r in rows:
            d=r['geometry'][what]-r[control][what]
            by_task[r['instruction']].append(d);by_scene[r['scene']].append(d);diff.append(d)
        return dict(mean=float(np.mean(diff)),geometry_higher=sum(v>0 for v in diff),control_higher=sum(v<0 for v in diff),
                    task_95=interval(by_task),scene_95=interval(by_scene))
    paired={control:{k:contrast(control,k) for k in ('success','steps','calls')} for control in ('free','fixed8')}
    for control,values in paired.items():
        scene_net=Counter()
        for r in rows:scene_net[r['scene']]+=r['geometry']['success']-r[control]['success']
        counts=Counter({0:1})
        for net in filter(None,scene_net.values()):
            nxt=Counter()
            for total,count in counts.items():
                nxt[total+net]+=count
                nxt[total-net]+=count
            counts=nxt
        total=abs(sum(scene_net.values()))
        values['success']['scene_sign_sensitivity']=dict(nonzero=sum(bool(v) for v in scene_net.values()),
            two_sided_p=sum(k for v,k in counts.items() if abs(v)>=total)/sum(counts.values()),scene_net=dict(scene_net))
    solved=Counter(sum(row[m]['success'] for m in modes) for row in rows)
    agreement=dict(all_solved=solved[3],all_failed=solved[0],mixed=solved[1]+solved[2],
                   any_solved=len(rows)-solved[0])
    path=study/'full_transfer/combined.json'
    write(path,dict(tasks=len(tasks),scenes=len(scenes),starts=sorted(waves),paired_starts=len(rows),arms=arms,contrasts=paired,agreement=agreement,rows=rows))
    print(path,sorted(waves),arms,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',type=Path);a=p.parse_args();aggregate(a.study)
