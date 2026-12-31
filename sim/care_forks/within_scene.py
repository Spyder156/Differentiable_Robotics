"""Evaluate whether a score orders two differently consequential moments of the very same episode."""
import json
from pathlib import Path
import numpy as np
from study import ROOT,record,digest
from predict import METHODS,data
from report import interval

def register():
    record(ROOT/'within_scene_protocol.json',dict(program=digest(Path(__file__)),comparison='Retain reached, exact events; deduplicate identical scene and fork tick, then take positive–negative event pairs only within the same physical reset. Vote 1, .5 or 0 for correct, tied or incorrect score order, then average within reset. Compare the result to the identically evaluated task-time model. Primary target sensitivity uses all six outcomes; separate pace-only sensitivity excludes extra queries. An honest primary action score is used: any-consequence output for sensitivity, and slow-minus-normal for whether slowing helps. Evaluate every frozen model and all source folds, with instruction-cluster resampling. Report pair/reset/instruction support, retaining nonsupported states in original test denominator.'),True)

def evaluate(split):
    d,g=data(split);p=ROOT/'fits'/({'fit':'source_cv','validation':'validation_predictions','test':'test_predictions'}[split]+'.npz')
    with np.load(p)as z:
        pos={v:i for i,v in enumerate(z['ids'])};ix=[pos[v]for v in d['id']];scores={k:z[k][ix]for k in METHODS}
    members={}
    for i,(scene,t)in enumerate(zip(d['scene'],d['fork'])):members.setdefault(str(scene),{}).setdefault(int(t),i)
    out={}
    for condition,labels,col in [('any_change',np.ptp(g,1)>0,-1),('pace_change',np.ptp(g[:,[0,1,3]],1)>0,-1),('slow_better',g[:,1]>g[:,0],1)]:
        scenes=[];unmatched=[]
        for scene,items in members.items():
            indices=list(items.values());pair=[(a,b)for a in indices if labels[a]for b in indices if not labels[b]]
            if not pair:unmatched.append(scene);continue
            results={}
            for n in METHODS:
                sc=scores[n][:,col];gaps=np.array([sc[a]-sc[b]for a,b in pair]);results[n]=float(np.mean((gaps>0)+.5*(gaps==0)))
            scenes.append(dict(scene=scene,group=scene.rsplit('_i',1)[0],pairs=len(pair),scores=results))
        groups=np.array([s['group']for s in scenes]);res=dict(ordered_pairs=sum(s['pairs']for s in scenes),supported_resets=len(scenes),unsupported_resets=len(unmatched),instructions=len(set(groups)),methods={})
        if scenes:
            for n in METHODS:
                v=np.array([r['scores'][n]for r in scenes]);delta=v-np.array([r['scores']['task_time']for r in scenes]);res['methods'][n]=dict(within_reset_concordance=float(v.mean()),ci=interval(v,groups),vs_task_time=float(delta.mean()),vs_task_time_ci=interval(delta,groups))
        out[condition]=res
    return out

if __name__=='__main__':
    import sys
    register()
    if sys.argv[1]=='score':
        assert (ROOT/'test/release/verified.json').is_file()
        record(ROOT/'within_scene.json',{s:evaluate(s)for s in ('fit','validation','test')})
