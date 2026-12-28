"""Within each instruction, compare five examples of that task versus 25 demos of other tasks."""
from pathlib import Path
import argparse,json
import numpy as np
from measure import one,rates,paired
from prefixes import compare,digest


def score(study,partial):
    manifest=study/"protocol.json";spec=json.loads(manifest.read_text());rows=[];audits=[];memo=study/"score_cache";memo.mkdir(exist_ok=True)
    for s in spec["seeds"]:
        lock=study/"locks"/f"s{s}.json"
        if not lock.exists():
            if partial:continue
            raise FileNotFoundError(lock)
        cert=json.loads(lock.read_text());assert cert["protocol"]==digest(manifest);lh=digest(lock)
        for case in spec["cases"]:
            observed={}
            for arm in spec["modes"]:
                tag=f"{arm}_{s}";p=study/"native"/f"{case['suite']}_t{case['task']:02d}_i{case['init']:02d}_{tag}.npz"
                if not p.exists():
                    if partial:continue
                    raise FileNotFoundError(p)
                dest=memo/(p.stem+".json")
                if not dest.exists():dest.write_text(json.dumps(one(p)))
                r=json.loads(dest.read_text());assert r["weight"]==cert["weights"][tag] and r["lock"]==lh
                r["trained_fold"]=arm
                if case["suite"]=="10"and arm!="no_extra":r["kind"]="own_five"if (arm=="even")==((case["task"]%2)==0)else "other_tasks"
                rows.append(r)
                with np.load(p)as f:observed[r["kind"]]={k:f[k]for k in ("q","a","img","start")}
            for a,b in (("other_tasks","own_five"),("no_extra","own_five"),("no_extra","other_tasks"),("no_extra","even"),("no_extra","odd")):
                if a in observed and b in observed:audits.append(dict(**case,seed=s,a=a,b=b,**compare(observed[a],observed[b])))
    miss=[x for x in audits if not(x["start_equal"]and x["shared_prefix_front_equal"]and x["shared_prefix_q_equal"])]
    groups={}
    for dom,stages,comparisons in (("long",("no_extra","other_tasks","own_five"),(("other_tasks","own_five"),("no_extra","own_five"),("no_extra","other_tasks"))),("familiar",("no_extra","even","odd"),(("no_extra","even"),("no_extra","odd")))):
        sub=[r for r in rows if r["exposure"]==dom];result=[]
        for a,b in comparisons:
            excluded={(r["suite"],r["task"],r["init"],r["seed"])for r in miss if r["a"]==a and r["b"]==b}
            exact=[r for r in sub if (r["suite"],r["task"],r["init"],r["seed"])not in excluded]
            for metric in ("success","grasp","lift"):
                val=paired(sub,a,b,metric,metric!="success")
                if val:result.append(dict(primary=val,strict=paired(exact,a,b,metric,metric!="success")))
        groups[dom]=dict(rates={m:rates([r for r in sub if r["kind"]==m])for m in stages},comparisons=result)
    expected=len(spec["cases"])*len(spec["modes"])*len(spec["seeds"])
    if not partial:assert len(rows)==expected
    out=dict(observed=len(rows),expected=expected,complete=len(rows)==expected,groups=groups,rows=rows,physical_prefix_checks=len(audits),physical_prefix_mismatches=miss,registered_support=spec["selected"],
      caveat="Each fit loads 25 of 379 originally unseen demonstrations and leaves out 354. Across both parity folds the union is 50 support demos, leaving the other 329 unused by all fine-tunes. This panel is independently labeled few-shot and cannot establish zero-shot long-horizon transfer.")
    dest=study/"scores.json";tmp=dest.with_suffix(".part");tmp.write_text(json.dumps(out,indent=2));tmp.replace(dest)
    print(len(rows),"/",expected,"physical runs;",len(miss),"input mismatches")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("study",type=Path);p.add_argument("--partial",action="store_true");a=p.parse_args();score(a.study,a.partial)
