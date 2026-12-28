"""Matched native diagnosis of the wrist approach point, finger closure and directional sham."""
import json,hashlib,argparse,collections
from pathlib import Path
import numpy as np


def read(p):return json.loads(p.read_text())


def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def first(mask):
    a=np.flatnonzero(mask);return int(a[0]) if len(a) else None


def positive_runs(mask,n):
    edges=np.flatnonzero(np.diff(np.r_[False,mask,False]));return any(b-a>=n for a,b in zip(edges[::2],edges[1::2]))


def analyze(root,partial=False):
    proto=read(root/"protocol.json"); rows=[];checks=[];comparisons=[]
    for case in proto["cohort"]:
        tag=f'{case["suite"]}_{case["task"]}_{case["init"]}';allruns={}
        files=[root/"native"/(tag+"_"+m+".npz") for m in proto["variants"]]
        if partial and not all(f.is_file() and (root/"receipts"/(f.stem+".json")).is_file() for f in files):continue
        for m,p in zip(proto["variants"],files):
            receipt=read(root/"receipts"/(p.stem+".json"));assert sha(p)==receipt["sha256"] and p.stat().st_size==receipt["size"]
            with np.load(p,allow_pickle=False) as f:a={k:f[k] for k in f.files if k!="rgb"}
            assert str(a["lock"])==sha(root/"native_lock.json")
            assert str(a["target"])==case["target"] and list(a["terminals"])==[a["objects"].tolist().index(case["target"])]
            assert a["steps"]==len(a["applied"])==len(a["q"]) and np.array_equal(a["issued"],np.arange(0,int(a["steps"]),10))
            assert bool(a["goal"])==bool(a["clauses"][-1].all())
            term=int(a["terminals"][0]);non=np.flatnonzero(~np.isin(np.arange(len(a["objects"])),np.r_[[term],a["receivers"]]))
            grasp=a["grasp"][:,term];lift=grasp&(a["rise"][:,term]>=.025);finger=a["finger"][:,term].any(1)
            dist=np.linalg.norm(a["grasp_point"]-a["q"][:,:3],axis=1);g=np.array(a["goal_clauses"].item());goals=json.loads(str(g));flags=a["clauses"]
            placed=any(c[0] in ("on","in") and not flags[0,i] and flags[:,i].any() for i,c in enumerate(goals))
            v=dict(case=tag,suite=case["suite"],task=case["task"],group=case["group"],init=case["init"],mode=m,target=case["target"],
                   goal=bool(a["goal"]),place=bool(placed),contact=bool(finger.any()),grasp=bool(grasp.any()),grasp3=positive_runs(grasp,3),
                   lift=bool(lift.any()),wrong_grasp=bool(a["grasp"][:,non].any()),switches=int(np.count_nonzero(np.diff(a["applied"][:,6]))),
                   steps=int(a["steps"]),calls=len(a["issued"]),close=positive_runs(a["applied"][:,6]>.5,5),
                   first_touch=first(finger),first_grasp=first(grasp),first_lift=first(lift),closest_template_mm=float(dist.min()*1000),
                   any_movable_target_held_rise_mm=float(a["rise"][:,term][grasp].max()*1000) if grasp.any() else None,
                   window=int(a["window_controls"]),onset=int(a["onset"]),silent_arm_axes_3_5=bool(np.array_equal(a["applied"][:,3:6],a["nominal"][:,3:6])),
                   initial=str(a["initial"]),camera=str(a["camera"]))
            allruns[m]=(a,v,dist,finger,grasp,lift);rows.append(v)
        assert len({e[1]["initial"] for e in allruns.values()})==len({e[1]["camera"] for e in allruns.values()})==1
        starts={r[1]["onset"] for m,r in allruns.items() if m!="parent"};assert len(starts)==1;on=starts.pop()
        parent=allruns["parent"][0]
        for m,(a,v,dist,ct,gr,lf) in allruns.items():
            assert v["silent_arm_axes_3_5"]
            if m in ("parent","close"):assert np.array_equal(a["applied"][:,:6],a["nominal"][:,:6])
            if m in ("parent","xyz"):assert np.array_equal(a["applied"][:,6],a["nominal"][:,6])
            t=on+38;slice_end=min(len(ct),on+71)
            v["within_window_target_touch"]=bool(ct[on:slice_end].any());v["within_window_target_grasp"]=bool(gr[on:slice_end].any());v["within_window_target_lift"]=bool(lf[on:slice_end].any())
            v["template_mm_at_closure"]=float(1000*dist[t]) if t<len(dist) else None
            v["surface_mm_at_closure"]=float(1000*a["pad"][t,0].max()) if t<len(a["pad"]) else None
            length=min(len(a["applied"]),on+70)
            pre=all(np.array_equal(a[k][:on+1],parent[k][:on+1]) for k in ("pos","pad","grasp","q","object_pose","clauses"))
            acts=np.array_equal(a["applied"][:on],parent["applied"][:on])
            clip=np.all(np.abs(a["applied"][on:length,:3])<=.800001) if m in ("xyz","xyz_close","rotated_close") else True
            if m in ("close","xyz_close","rotated_close"):assert np.array_equal(a["applied"][on:length,6],np.where(np.arange(length-on)<38,-1.,1.))
            outside=np.r_[np.arange(min(on,len(a["applied"]))),np.arange(on+70,len(a["applied"]))]
            assert np.array_equal(a["applied"][outside],a["nominal"][outside])
            v["physical_prefix_exact"]=bool(pre and acts);assert clip
        lhs=allruns["xyz_close"][0];rhs=allruns["rotated_close"][0];n=min(int(lhs["window_controls"]),int(rhs["window_controls"]))
        source=lhs["applied"][on:on+n,:3];dest=rhs["applied"][on:on+n,:3];sign=int(rhs["rotation_sign"])
        expected=np.stack([-sign*source[:,1],sign*source[:,0],source[:,2]],1)
        assert np.array_equal(dest,expected)
        checks.append(dict(case=tag,onset=on,common_finger_schedule=True,all_native_resets_match=True,prewindow_all=all(v[1]["physical_prefix_exact"] for v in allruns.values()),
                           original_direction_matched_ticks=n,extended_sham_tail=max(0,int(rhs["window_controls"])-int(lhs["window_controls"])),
                           maximum_common_squared_norm_error=float(np.max(np.abs((source*source).sum(1)-(dest*dest).sum(1)))) if n else 0))
        for l,r in (("close","parent"),("xyz","parent"),("xyz_close","parent"),("xyz_close","close"),("xyz_close","xyz"),("xyz_close","rotated_close")):
            comparisons.append(dict(case=tag,group=case["group"],pair=l+"_vs_"+r,**{k:int(allruns[l][1][k])-int(allruns[r][1][k]) for k in ("goal","place","grasp","lift","contact")}))
    totals={};effects={}
    for group in ("familiar","withheld10","unseen90","all_heldout","all"):
        runs=[v for v in rows if group=="all" or v["group"]==group or (group=="all_heldout" and v["group"]!="familiar")]
        for m in proto["variants"]:
            rs=[r for r in runs if r["mode"]==m];dist=[r["template_mm_at_closure"] for r in rs if r["template_mm_at_closure"] is not None]
            totals[group+"/"+m]=dict(n=len(rs),**{k:sum(r[k] for r in rs) for k in ("goal","place","contact","grasp","grasp3","lift","wrong_grasp","close","switches","calls","steps","within_window_target_grasp","within_window_target_lift")},
                             median_wrist_template_at_close_mm=float(np.median(dist)) if dist else None,below25mm_at_close=sum(v<25 for v in dist))
        for pair in sorted({v["pair"] for v in comparisons}):
            rr=[v for v in comparisons if v["pair"]==pair and (group=="all" or v["group"]==group or (group=="all_heldout" and v["group"]!="familiar"))]
            effects[group+"/"+pair]={k:dict(gained=sum(v[k]>0 for v in rr),lost=sum(v[k]<0 for v in rr)) for k in ("goal","place","contact","grasp","lift")}
    if not partial:assert len(rows)==55 and len(checks)==11
    out=dict(n=len(rows),records=rows,checks=checks,total=totals,effects=effects,paired=comparisons)
    (root/("partial.json" if partial else "results.json")).write_text(json.dumps(out,indent=2,allow_nan=False)+"\n");return out

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("root",type=Path);a.add_argument("--partial",action="store_true");q=a.parse_args();print(analyze(q.root,q.partial)["n"])
