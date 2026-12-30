"""Paired uncertainty for camera rankings, clustering repeated siblings and instructions."""
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from mirror import BASE, write

H=BASE/'contact'


def rows(data, split):
    modes=data['mode']; groups=data['group']; target=data['hold']; tasks=data['task_name']
    high=[];low=[];scene=[];task=[]
    for g in np.unique(groups[data['split']==split]):
        inds=np.flatnonzero(groups==g);clean=inds[modes[inds]=='nominal'];assert len(clean)==1
        for i in inds:
            if target[i]!=target[clean[0]]:
                a,b=(i,clean[0]) if target[i] else (clean[0],i)
                high.append(a);low.append(b);scene.append(g);task.append(tasks[i]);assert tasks[i]==tasks[clean[0]]
    return np.array(high),np.array(low),np.array(scene),np.array(task)


def boot(delta, labels):
    unique,inv=np.unique(labels,return_inverse=True);cnt=np.bincount(inv);sums=np.bincount(inv,weights=delta)
    rng=np.random.default_rng(224105);draw=rng.integers(0,len(unique),size=(5000,len(unique)))
    val=sums[draw].sum(1)/cnt[draw].sum(1)
    return dict(units=len(unique),interval_pp=(100*np.quantile(val,[.025,.975])).tolist())


def compare(data, receipts):
    tables={}
    for split in ('newlayout','newtask'):
        hi,lo,scene,tasks=rows(data,split);refs={};results={}
        for name,record in receipts.items():
            with np.load(record.parent/'utility.npz') as scores:
                assert np.array_equal(scores['id'],data['id'])
                for head in ('vision','fingers','both'):
                    values=scores[head+'_score'];d=values[hi]-values[lo]
                    refs[name+'/'+head]=(d>0).astype(float)+.5*(d==0)
        def summarize(diff):
            return dict(pairs=len(diff),percentage_points=float(100*diff.mean()),task_cluster=boot(diff,tasks),matched_scene_cluster=boot(diff,scene),by_task={t:float(100*diff[tasks==t].mean())for t in sorted(set(tasks))})
        for key,values in refs.items():
            cam,head=key.split('/');rs=dict(rank=summarize(values));comparison_keys=[cam+'/fingers','initial_compact/'+head,'released_dino/'+head,'released_v1c/'+head,'fixed_11_9600/'+head,'intact_fixed_11_2400/'+head]
            rs['paired_difference']={s:summarize(values-refs[s])for s in comparison_keys if s in refs and s!=key};results[key]=rs
        tables[split]=results
    return tables


def main():
    while not(H/'camera_list.json').exists():time.sleep(10)
    expected=set(json.loads((H/'camera_list.json').read_text())['models'])
    with np.load(H/'labels.npz') as inp:data={k:inp[k]for k in inp.files}
    last=set()
    while True:
        receipts={p.parent.name:p for p in (H/'encoders').glob('*/complete.json')}
        if set(receipts)!=last:
            payload=dict(source=hashlib.sha256((H/'source_lock.json').read_bytes()).hexdigest(),completed={k:hashlib.sha256(p.read_bytes()).hexdigest()for k,p in receipts.items()},
                         interval='5,000 paired bootstrap draws. Instruction clusters span all groups of each named task; matched scene clusters retain its sibling perturbations. New-task inspection is retrospective and the number of distinct tasks is small.',results=compare(data,receipts))
            write(H/'paired_intervals.json',(json.dumps(payload,indent=2,allow_nan=False)+'\n').encode());last=set(receipts)
        if last==expected:return
        time.sleep(25)


if __name__=='__main__':main()
