"""Analyze the sham and bidirectional relocation experiment at matched starts and across directions."""
import argparse,json,os,sys
from pathlib import Path
import numpy as np
root_code=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root_code/"continuity_reference"))
from analyze import summarize,sha,loadjson
from physics import compare

def link(dst,src):
    if dst.exists():return
    dst.symlink_to(os.path.relpath(src,dst.parent))

def summary(root,partial=False):
    prior=root.parent/"continuity_reference"
    if not (prior/"protocol.json").exists():prior=root/"frozen_reference"
    spec=loadjson(root/"protocol.json");registered=loadjson(root/"calibration.json")["cases"]
    cases=[c for c in spec["cases"] if registered[c["suite"]+"_"+str(c["task"])]]
    ini=spec["fresh_init"];n=len(cases)*3*4;assert n==int((root/"expected.txt").read_text())
    src=loadjson(prior/"protocol.json");src["cases"]=cases;src["test_inits"]=[ini];src["n"]=len(cases)*4
    per={};layout_tests=[];rows=[];loc=[];checks=[]
    for layout in spec["layouts"]:
        sub=root/"views"/layout
        for key in ("native","receipts"):(sub/key).mkdir(exist_ok=True,parents=True)
        link(sub/"refs",prior/"refs");link(sub/"native_lock.json",root/"native_lock.json")
        (sub/"protocol.json").write_text(json.dumps(src,indent=2)+"\n")
        for c in cases:
            cid=c["suite"]+"_"+str(c["task"])+"_"+str(ini)
            for m in spec["variants"]:
                tag=cid+"_"+m;name=tag+"_"+layout
                for kind,suff in (("native",".npz"),("receipts",".json")):
                    f=root/kind/(name+suff)
                    if f.exists():link(sub/kind/(tag+suff),f)
        data=summarize(sub,partial=True);assert partial or data["n"]==src["n"]
        per[layout]=data
        for r in data["episodes"]:rows.append(dict(r,layout=layout))
        for r in data["checks"]:checks.append(dict(r,layout=layout))
        for r in data["localization"]:loc.append(dict(r,layout=layout))
    for c in cases:
        t=c["suite"]+"_"+str(c["task"]);cid=t+"_"+str(ini);a=root/"reset_audits"/(cid+"_sham.json")
        if partial and not a.exists():continue
        sham=loadjson(a)
        for lay,sign in (("sham",0),("plus",1),("minus",-1)):
            f=root/"reset_audits"/(cid+"_"+lay+".json")
            if partial and not f.exists():continue
            v=sign*np.array(registered[t]["direction"])
            layout_tests.append(dict(task=t,scene=cid,group="familiar" if c["group"]=="familiar" else "heldout",layout=lay,intended_mm=(1000*v).tolist(),**compare(sham,loadjson(f),c["target"],v)))
    passes={(r["task"],r["layout"]):r["feasible"] for r in layout_tests};totals={};paired={};regr=[];disp={};interaction={}
    for g in ("all","familiar","heldout"):
        for l in ("sham","plus","minus","moved","moved_feasible","all"):
            keep=lambda v:(g=="all" or v["group"]==g) and (v["layout"]==l or l=="all" or (l.startswith("moved") and v["layout"]!="sham" and (l!="moved_feasible" or passes.get((v["task"],v["layout"]),False))))
            ss=[v for v in rows if keep(v)];lo=[v for v in loc if keep(v)];bkey=g+"/"+l
            disp[bkey]={k:float(np.median([r[k] for r in lo])) if lo else None for k in ("zero_mm","visual_mm")}
            for m in spec["variants"]:
                subset=[v for v in ss if v["mode"]==m];totals[bkey+"/"+m]=dict(n=len(subset),**{k:sum(v[k] for v in subset) for k in ("touch","grasp","lift","place","goal","calls","steps")})
            for a,b in (("visual","unshifted"),("visual","replay"),("visual","parent"),("unshifted","replay")):
                A={(v["task"],v["layout"]):v for v in ss if v["mode"]==a};B={(v["task"],v["layout"]):v for v in ss if v["mode"]==b};assert A.keys()==B.keys()
                out={}
                for event in ("lift","goal","place","grasp","touch"):
                    delta={k:int(u[event])-int(B[k][event]) for k,u in A.items()};out[event]=[sum(v>0 for v in delta.values()),sum(v<0 for v in delta.values())]
                    if delta and event in ("lift","goal"):
                        ts=sorted({k[0] for k in delta});grp=np.array([np.mean([v for k,v in delta.items() if k[0]==t]) for t in ts])
                        rng=np.random.default_rng(1759);boot=grp[rng.integers(len(grp),size=(8000,len(grp)))].mean(axis=1)
                        out[event+"_task_ci95_pp"]=(100*np.quantile(boot,[.025,.975])).tolist()
                paired[bkey+"/"+a+"_vs_"+b]=out
        for endpoint in ("lift","goal"):
            val=[]
            for c in cases:
                t=c["suite"]+"_"+str(c["task"])
                q={(v["mode"],v["layout"]):int(v[endpoint]) for v in rows if v["task"]==t and (g=="all" or v["group"]==g)}
                if len(q)!=12:continue
                ds={l:q["visual",l]-q["unshifted",l] for l in spec["layouts"]}
                val.append((ds["plus"]+ds["minus"])/2-ds["sham"])
            interaction[g+"/"+endpoint]=dict(tasks=len(val),moved_minus_sham_improvement_pp=100*float(np.mean(val)) if val else None)
    if not partial:assert len(rows)==n and len(checks)==len(cases)*3 and len(layout_tests)==len(cases)*3
    d=dict(n=len(rows),expected=n,eligible=registered,episodes=rows,localization=loc,physical_resets=layout_tests,checks=checks,groups=totals,paired=paired,median_localization=disp,interaction=interaction)
    (root/("partial.json" if partial else "results.json")).write_text(json.dumps(d,indent=2,allow_nan=False)+"\n");return d

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("--partial",action="store_true");x=p.parse_args();print(summary(x.root,x.partial)["n"])
