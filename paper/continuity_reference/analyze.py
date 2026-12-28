"""Score only complete matched groups and audit physical starts, visual displacement, budgets and controls."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def loadjson(path):return json.loads(path.read_text())


def summarize(root, partial=False):
    p=loadjson(root/"protocol.json");lock=sha(root/"native_lock.json")
    rows=[];loc=[];cases=[];pair=[];tags=("touch","grasp","lift","place","goal")
    for c in p["cases"]:
        tag=c["suite"]+"_"+str(c["task"]);ref_file=root/"refs"/(tag+".npz")
        with np.load(ref_file) as f:ref={k:f[k] for k in ("action","q","center","grasp","release","lift","K","E")}
        for ini in p["test_inits"]:
            scene=tag+"_"+str(ini);group="familiar" if c["group"]=="familiar" else "heldout";co={}
            paths=[root/"native"/(scene+"_"+m+".npz") for m in p["variants"]]
            if partial and not all(x.exists() and (root/"receipts"/(x.stem+".json")).exists() for x in paths):continue
            for m,path in zip(p["variants"],paths):
                rc=loadjson(root/"receipts"/(path.stem+".json"));assert rc["sha256"]==sha(path) and rc["size"]==path.stat().st_size
                with np.load(path) as f:d={k:f[k] for k in f.files if k!="rgb"}
                assert str(d["lock"])==lock and np.array_equal(d["issued"],np.arange(0,len(d["applied"]),10))
                n=len(d["applied"]);z=min(len(ref["action"]),n)
                if m=="parent":assert np.array_equal(d["nominal"],d["applied"])
                else:
                    assert np.array_equal(d["applied"][z:],d["nominal"][z:])
                    assert np.array_equal(d["applied"][:z,6],ref["action"][:z,6])
                    if m=="replay":assert np.array_equal(d["applied"][:z],ref["action"][:z])
                    if m=="visual":assert np.array_equal(d["estimated_delta"],d["applied_delta"])
                    else:assert not d["applied_delta"].any()
                name=d["object_names"].tolist().index(c["target"]);gr=d["grasp"][:,name];held=gr&(d["rise"][:,name]>=.025)
                flags=d["clauses"];goals=json.loads(str(d["goal_clauses"]));assert bool(flags[-1].all())==bool(d["goal"])
                place=any(g[0] in ("in","on") and not flags[0,j] and flags[:,j].any() for j,g in enumerate(goals))
                tick=int(ref["grasp"]);at=tick if tick<n else None
                event=lambda x:int(np.flatnonzero(x)[0]) if np.any(x) else None
                r=dict(scene=scene,task=tag,init=ini,group=group,mode=m,source=c["source"],target=c["target"],touch=bool(d["finger"][:,name].any()),
                       grasp=bool(gr.any()),lift=bool(held.any()),place=bool(place),goal=bool(d["goal"]),steps=n,calls=len(d["issued"]),
                       first_grasp=event(gr),first_lift=event(held),reference_commands=z if m!="parent" else 0,
                       handoff_to_act=bool(n>len(ref["action"])) if m!="parent" else False,terminal_grasp=bool(gr[-1]))
                rows.append(r);co[m]=(r,d)
            d=co["parent"][1]
            cols=("initial","camera","estimated_delta","source_pixel","match_pixel");assert all(all(np.array_equal(v[1][k],d[k]) for k in cols) for v in co.values())
            assert all(np.array_equal(v[1]["q"][0],d["q"][0]) for v in co.values())
            true=1000*(d["pos"][0,d["object_names"].tolist().index(c["target"]),:2]-ref["center"][:2])
            pred=1000*d["estimated_delta"][:2]
            loc.append(dict(scene=scene,task=tag,group=group,zero_mm=float(np.linalg.norm(true)),visual_mm=float(np.linalg.norm(true-pred)),true_mm=true.tolist(),
                            prediction_mm=pred.tolist(),source_uv=d["source_pixel"].tolist(),pred_uv=d["match_pixel"].tolist()))
            # Verify both feedback arms independently from recorded robot measurements and the sealed source.
            from matcher import weight
            from scipy.spatial.transform import Rotation as Rot
            for m in ("unshifted","visual"):
                dd=co[m][1];n=min(len(ref["q"]),len(dd["applied"]));q=dd["q"][:n];delta=dd["applied_delta"];w=np.array([weight(i,ref) for i in range(n+1)])
                err=(Rot.from_rotvec(ref["q"][:n,3:6])*Rot.from_rotvec(q[:,3:6]).inv()).as_rotvec()
                xyz=14*(ref["q"][:n,:3]+w[:-1,None]*delta-q[:,:3])+ref["action"][:n,:3]+np.diff(w)[:,None]*delta/.05
                expected=ref["action"][:n].copy();expected[:,:3]=np.clip(xyz,-1,1);expected[:,3:6]=np.clip(ref["action"][:n,3:6]+2*err,-1,1)
                assert np.allclose(expected,dd["applied"][:n],rtol=0,atol=2e-7),m
            x=co["unshifted"][1];y=co["visual"][1];n=min(len(x["applied"]),len(y["applied"]));diff=np.flatnonzero(np.any(x["applied"][:n]!=y["applied"][:n],axis=1))
            f=int(diff[0]) if len(diff) else n;assert np.array_equal(x["q"][:min(f+1,n)],y["q"][:min(f+1,n)])
            first_xyz=f==n or np.array_equal(x["applied"][f,3:],y["applied"][f,3:]);assert first_xyz
            cases.append(dict(scene=scene,physical_start=True,first_direction_change=int(f) if f<n else None,q_actions_same_to_fork=True,first_change_only_xyz=first_xyz))
            for a,b in (("visual","unshifted"),("visual","replay"),("visual","parent"),("unshifted","replay"),("replay","parent")):
                pair.append(dict(task=tag,scene=scene,group=group,comparison=a+"_vs_"+b,
                                 **{k:int(co[a][0][k])-int(co[b][0][k]) for k in tags}))
    totals={};comps={};disp={}
    for g in ("familiar","heldout","all"):
        keep=lambda r:g=="all" or r["group"]==g
        l=[v for v in loc if keep(v)]
        disp[g]={k:float(np.median([v[k] for v in l])) if l else None for k in ("zero_mm","visual_mm")}
        disp[g]["n"]=len(l)
        for m in p["variants"]:
            a=[r for r in rows if r["mode"]==m and keep(r)]
            totals[g+"/"+m]=dict(n=len(a),**{k:sum(r[k] for r in a) for k in tags+("steps","calls","reference_commands")})
        for k in sorted({v["comparison"] for v in pair}):
            d=[x for x in pair if x["comparison"]==k and keep(x)]
            comps[g+"/"+k]={tag:[sum(z[tag]>0 for z in d),sum(z[tag]<0 for z in d)] for tag in tags}
            if d:
                rng=np.random.default_rng(155);tt=sorted(set(v["task"] for v in d))
                for tag in ("lift","goal"):
                    mean=np.array([np.mean([v[tag] for v in d if v["task"]==t]) for t in tt])
                    boot=mean[rng.integers(len(tt),size=(8000,len(tt)))].mean(axis=1)
                    comps[g+"/"+k][tag+"_cluster95_pp"]=(100*np.quantile(boot,[.025,.975])).tolist()
    if not partial:assert len(rows)==72 and len(cases)==18
    result=dict(n=len(rows),episodes=rows,groups=totals,paired=comps,per_scene_pairs=pair,localization=loc,median_localization=disp,checks=cases)
    (root/("partial.json" if partial else "results.json")).write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("--partial",action="store_true");a=p.parse_args();print(summarize(a.root,a.partial)["n"])
