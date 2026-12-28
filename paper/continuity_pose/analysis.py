"""Verify task-level physical return, source pose tracking and matched angular sham."""
import json,hashlib,argparse,collections
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from pose_math import template_world


def read(p):return json.loads(p.read_text())

def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def first(x):
    a=np.flatnonzero(x);return int(a[0]) if len(a) else None


def analyze(root,partial=False):
    spec=read(root/"protocol.json");cal=read(root/"calibration.json")
    assert cal["all_grasp"] and cal["all_held_lift"] and cal["axes_positive"]
    rows=[];checks=[];contrasts=[]
    for case in spec["cohort"]:
        cid=f'{case["suite"]}_{case["task"]}_{case["init"]}'
        paths=[root/"native"/(cid+"_"+m+".npz") for m in spec["variants"]]
        if partial and not all(p.exists() and (root/"receipts"/(p.stem+".json")).exists() for p in paths):continue
        refpath=root/"templates"/(case["target"]+".npz")
        with np.load(refpath) as f:ref={k:f[k] for k in f.files}
        source_name=str(ref["src"])+"__normal.npz"
        source=root/"source_measurements"/source_name
        if not source.exists():source=root.parent/"continuity_acquisition/result"/source_name
        with np.load(source) as a:
            oi=a["objects"].tolist().index(case["target"]);gr=a["grasp"][:,oi];g=int(np.flatnonzero(gr&(a["rise"][:,oi]>=.025))[0])
            while g>0 and gr[g-1]:g-=1
        ref_contact=g-int(ref["begin"]);assert 0<=ref_contact<len(ref["action"])
        data={}
        for m,p in zip(spec["variants"],paths):
            rr=read(root/"receipts"/(p.stem+".json"));assert rr["sha256"]==sha(p) and rr["size"]==p.stat().st_size
            with np.load(p) as f:a={k:f[k] for k in f.files if k!="rgb"}
            assert str(a["lock"])==sha(root/"native_lock.json")
            assert np.array_equal(a["issued"],np.arange(0,int(a["steps"]),10));assert bool(a["goal"])==bool(a["clauses"][-1].all())
            data[m]=a
        parent=data["parent"];on=int(data["pose"]["onset"]);span=int(data["pose"]["span"])
        assert all(int(v["onset"])==on and int(v["span"])==span for k,v in data.items() if k!="parent")
        assert len({a["initial"].item() for a in data.values()})==len({a["camera"].item() for a in data.values()})==1
        fam={}
        for m,a in data.items():
            prefix_ok=all(np.array_equal(a[k][:on+1],parent[k][:on+1]) for k in ("q","pos","grasp","object_pose","pad","clauses"))
            prefix_ok &= np.array_equal(a["applied"][:on],parent["applied"][:on])
            K=len(a["applied"]);window=min(span,K-on);assert window>=0
            if m!="parent":
                assert np.array_equal(a["applied"][on:on+window,6],np.r_[np.full(24,-1),ref["action"][:,6]][:window])
                outside=np.r_[np.arange(on),np.arange(on+span,K)]
                assert np.array_equal(a["applied"][outside],a["nominal"][outside])
            if m=="position":assert np.array_equal(a["applied"][:,3:6],a["nominal"][:,3:6])
            if m=="parent":assert np.array_equal(a["applied"],a["nominal"])
            target=int(a["terminals"][0]);wrong=np.flatnonzero(~np.isin(np.arange(len(a["objects"])),np.r_[[target],a["receivers"]]))
            gr=a["grasp"][:,target];lift=gr&(a["rise"][:,target]>=.025);ct=a["finger"][:,target].any(1);flags=a["clauses"]
            place=any(k[0] in ("in","on") and not flags[0,j] and flags[:,j].any() for j,k in enumerate(json.loads(str(a["goal_clauses"]))))
            tick=on+24+ref_contact;wp,rot=template_world(a["object_pose"][on],ref,ref_contact)
            if tick<K:
                mm=float(1000*np.linalg.norm(wp-a["q"][tick,:3]));deg=float(np.rad2deg((rot*Rot.from_rotvec(a["wrist_rotation"][tick]).inv()).magnitude()))
            else:mm=deg=None
            e=np.flatnonzero(np.diff(np.r_[False,gr,False]));sust=any(j-i>=3 for i,j in zip(e[::2],e[1::2]))
            v=dict(case=cid,suite=case["suite"],task=case["task"],group=case["group"],init=case["init"],target=case["target"],mode=m,goal=bool(a["goal"]),
                 place=bool(place),contact=bool(ct.any()),grasp=bool(gr.any()),grasp3=sust,lift=bool(lift.any()),wrong_grasp=bool(a["grasp"][:,wrong].any()),
                 held_lift_in_window=bool(lift[on:on+window+1].any()),first_contact=first(ct),first_grasp=first(gr),first_lift=first(lift),onset=on,
                 span=span,used=window if m!="parent" else 0,grasp_waypoint_tick=tick,position_error_mm=mm,orientation_error_deg=deg,steps=K,calls=len(a["issued"]),prefix_exact=bool(prefix_ok))
            rows.append(v);fam[m]=v
        a,b=data["pose"],data["angular_sham"];n=min(int(a["used"]),int(b["used"]));source=a["applied"][on:on+n,3:6];dest=b["applied"][on:on+n,3:6];sg=int(b["rotation_sign"])
        assert np.array_equal(dest,np.stack([-sg*source[:,1],sg*source[:,0],source[:,2]],1))
        x,y=data["position"],data["pose"];k=min(len(x["applied"]),len(y["applied"]));firstdiff=first(np.any(x["applied"][:k]!=y["applied"][:k],1))
        angular_only=firstdiff is None or np.array_equal(x["applied"][firstdiff,[0,1,2,6]],y["applied"][firstdiff,[0,1,2,6]])
        checks.append(dict(case=cid,physical_reset_exact=True,all_prewindow_prefixes=all(v["prefix_exact"] for v in fam.values()),first_position_vs_pose_difference=firstdiff,
             initial_difference_only_orientation=bool(angular_only),matched_angular_directions=n,extended_sham_tail=max(0,int(b["used"])-int(a["used"]))))
        for l,r in (("position","parent"),("pose","position"),("pose","parent"),("pose","angular_sham")):
            contrasts.append(dict(case=cid,comparison=l+"_vs_"+r,group=case["group"],**{k:int(fam[l][k])-int(fam[r][k]) for k in ("contact","grasp","lift","place","goal")}))
    stats={};effects={}
    for g in ("familiar","withheld10","unseen90","all_heldout","all"):
        sel=lambda v:g=="all" or v["group"]==g or (g=="all_heldout" and v["group"]!="familiar")
        for m in spec["variants"]:
            r=[v for v in rows if v["mode"]==m and sel(v)]
            s=dict(n=len(r),**{k:sum(v[k] for v in r) for k in ("goal","place","contact","grasp","grasp3","lift","wrong_grasp","held_lift_in_window","steps","calls")})
            for k in ("position_error_mm","orientation_error_deg"):
                vals=[v[k] for v in r if v[k] is not None];s["median_"+k]=float(np.median(vals)) if vals else None
            stats[g+"/"+m]=s
        for c in sorted({v["comparison"] for v in contrasts}):
            r=[v for v in contrasts if v["comparison"]==c and sel(v)]
            effects[g+"/"+c]={k:[sum(v[k]>0 for v in r),sum(v[k]<0 for v in r)] for k in ("contact","grasp","lift","place","goal")}
    if not partial:assert len(rows)==44 and len(checks)==11
    out=dict(n=len(rows),records=rows,total=stats,checks=checks,contrasts=contrasts,effects=effects)
    (root/("partial.json" if partial else "results.json")).write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("--partial",action="store_true");a=p.parse_args();print(analyze(a.root,a.partial)["n"])
