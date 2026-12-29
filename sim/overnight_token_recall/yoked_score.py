"""Audit whether scene-specific versus same-task donor attention slots change full native goals."""
import json
from pathlib import Path
import sys

import numpy as np

from score import common_inputs,sha,save,read,top3


def paired(rows,field):
    groups={}
    for r in rows:groups.setdefault((r["suite"],r["task"]),[]).append(r["attention_"+field]-r["yoked_"+field])
    sums=np.array([sum(v) for v in groups.values()]);sizes=np.array([len(v) for v in groups.values()])
    ix=np.random.default_rng(173).integers(0,len(sums),(10000,len(sums)))
    sample=sums[ix].sum(1)/sizes[ix].sum(1)
    return dict(n=len(rows),tasks=len(groups),attention=sum(r["attention_"+field] for r in rows),
        yoked=sum(r["yoked_"+field] for r in rows),wins=sum(r["attention_"+field]>r["yoked_"+field] for r in rows),
        losses=sum(r["attention_"+field]<r["yoked_"+field] for r in rows),task_interval=np.quantile(sample,[.025,.975]).tolist())


def score(root):
    dst=root/"yoked";assert (dst/"native.complete").exists()
    spec=read(dst/"protocol.json");assert len(spec["cases"])==16
    rows=[];digests={}
    for s in spec["seeds"]:
        for c in spec["cases"]:
            key=f"{c['suite']}_t{c['task']:02d}_i{c['init']:02d}"
            p=dst/"native"/f"{key}_yoked_{s}.npz";q=root/"native"/f"{key}_attention_{s}.npz"
            other=58-c["init"];f=root/"native"/f"{c['suite']}_t{c['task']:02d}_i{other:02d}_full_{s}.npz"
            for folder,path in (("yoked",p),("attention",q),("ordinary-donor",f)):digests[folder+"/"+path.name]=sha(path)
            with np.load(p) as y,np.load(q) as a,np.load(f) as donor:
                assert y["lock"].item()==sha(dst/"protocol.json")
                assert y["checkpoint"].item()==a["checkpoint"].item()==donor["checkpoint"].item()
                assert y["donor_native"].item()==f.name and sha(f)==y["donor_native_sha256"].item()
                assert int(y["init"])==int(a["init"])==c["init"] and int(donor["init"])==other
                assert np.array_equal(y["launch"],np.arange(0,int(y["steps"]),10))
                assert np.array_equal(y["a"],np.concatenate([v[:10] for v in y["proposal"]])[:int(y["steps"])])
                sel=y["selected_slots"];at=a["selected_slots"]
                which=np.minimum(np.arange(len(sel)),len(donor["launch"])-1)
                expected=np.zeros_like(sel);np.put_along_axis(expected,top3(donor["decoder_attention"])[which],True,axis=1)
                assert np.array_equal(sel,expected) and (sel.sum(1)==3).all()
                A={k:a[k] for k in ("start","a","q","img","z","launch","memory","normal_current","decoder_attention","source_full_plan","proposal")}
                Y={k:y[k] for k in A}
                result=common_inputs(A,Y)
                n=min(len(a["a"]),len(y["a"]));diff=np.flatnonzero(np.any(a["a"][:n]!=y["a"][:n],axis=1))
                stop=int(diff[0]) if len(diff) else n-1
                count=int((y["launch"]<=stop).sum());assert count>0 and len(at)>=count
                overlap=(sel[:count]&at[:count]).sum(1)
                assert np.array_equal(a["q"][:stop+1],y["q"][:stop+1]) and np.array_equal(a["img"][:stop+1],y["img"][:stop+1])
                for k in ("normal_current","source_full_plan","decoder_attention"):assert np.array_equal(a[k][:count],y[k][:count]),(p.name,k)
                def held(z):return int((z["grasp"][:,z["terminals"]]&(z["rise"][:,z["terminals"]]>=.025)).any())
                rows.append(dict(**c,seed=s,attention_goal=int(a["success"]),yoked_goal=int(y["success"]),attention_held=held(a),yoked_held=held(y),
                    named_targets=len(a["terminals"]),common_queries=count,different_mask_queries=int((overlap<3).sum()),
                    common_slots=int(overlap.sum()),first_command_difference=int(diff[0]) if len(diff) else None,
                    initial_exact=bool(np.array_equal(a["start"],y["start"])),common_audit=result))
    assert len(rows)==48 and all(r["initial_exact"] for r in rows)
    groups={}
    for group in ("all","familiar","unseen"):
        g=[r for r in rows if group=="all" or r["exposure"]==group]
        groups[group]=dict(goal=paired(g,"goal"),held=paired([r for r in g if r["named_targets"]],"held"))
    out=dict(new_native=48,physical_starts=16,fit_seeds=3,groups=groups,common_queries=sum(r["common_queries"] for r in rows),
             different_mask_queries=sum(r["different_mask_queries"] for r in rows),common_slots=sum(r["common_slots"] for r in rows),
             changed_trajectories=sum(r["first_command_difference"] is not None for r in rows),
             original_primary_files_at_registration=spec["primary_files_present_at_registration"],protocol=sha(dst/"protocol.json"))
    save(dst/"results.json",out);save(dst/"trials.json",rows);save(dst/"episode_digests.json",digests)


if __name__=="__main__":score(Path(sys.argv[1]))
