"""Summarize every frozen observer seed and its shared-support paired difference to the raw camera turn."""
import json
import numpy as np
from bank import R
from tangent_retrieval import clas,family
from report import diff
from train import savejson

def acc_groups(y,s,valid,groups):
    g={}
    for i,group in enumerate(groups):
        if valid[i]:g.setdefault(group,[]).append(i)
    ps=np.array([(i,j) for indices in g.values() for i in indices for j in indices if y[i]>y[j]],int)
    if not len(ps):return np.empty(0),np.empty(0,int)
    a,b=ps.T;d=s[a]-s[b]
    return np.where(abs(d)<1e-7,.5,(d>0).astype(float)),a
def main():
    import time
    while not (R/"turns_uniform.complete").exists():time.sleep(5)
    out=R/"turn_ensembles";out.mkdir(exist_ok=True);folder=R/"turn_retrieval";result={}
    physical={q["id"]:q for q in json.loads((R/"physics_inventory.json").read_text())["episodes"]}
    for split in ("newtask","newlayout"):
        result[split]={}
        with np.load(folder/("raw_"+split+".npz")) as f:
            ids=f["ids"];raw=f["turn"];vr=f["valid_turn"];y=f["y"]
        groups=np.array([physical[k]["group"] for k in ids]);fa=np.array([family(physical[k]["object"]) for k in ids]);tasks=np.array([physical[k]["task"] for k in ids])
        q=dict(y=y,group=groups,family=fa)
        for method in ("causal_all","prefix_all","orthogonal_causal_all","orthogonal_prefix_all","shuffled_causal_all","uniform_causal_all"):
            mats=[];ch=[];mask=[];cv=[];original=[]
            for seed in (11,22,33):
                path=folder/(method+"_s"+str(seed)+"_"+split+".npz")
                with np.load(path) as f:
                    assert np.array_equal(ids,f["ids"]);mats.append(f["turn"]);ch.append(f["chord"]);mask.append(f["valid_turn"]);cv.append(f["valid_chord"])
                original.append(json.loads(path.with_suffix(".json").read_text())["tests"]["ref_lift_h4/turn/signed"].get("concordance"))
            good=np.asarray(mask).all(0);gc=np.asarray(cv).all(0);st=np.mean(mats,axis=0);sc=np.mean(ch,axis=0)
            matched=good&vr
            a,ii=acc_groups(y,st,matched,groups);b,jj=acc_groups(y,raw,matched,groups);assert np.array_equal(ii,jj)
            di=diff(a,b,fa[ii]);dt=diff(a,b,tasks[ii]);use=good&gc;d,ix=acc_groups(y,st,use,groups);e,jx=acc_groups(y,sc,use,groups);assert np.array_equal(ix,jx)
            result[split][method]=dict(per_seed=original,ensemble=clas(q,None,st,good),chord=clas(q,None,sc,gc),
                paired_minus_camera_family=di,paired_minus_camera_task=dt,paired_minus_matching_chord_family=diff(d,e,fa[ix]))
            np.savez_compressed(out/(method+"_"+split+".npz"),ids=ids,y=y,turn=st,chord=sc,valid_turn=good,valid_chord=gc)
    savejson(out/"summary.json",result)
    (R/"turn_ensembles.complete").touch()
if __name__=="__main__":main()
