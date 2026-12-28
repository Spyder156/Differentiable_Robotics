"""Independent matched native endpoint analysis for the three regional sensory streams."""
from pathlib import Path
import argparse,json
import numpy as np
from measure import one,rates,paired
from prefixes import compare,digest

MODES=("raw","ema","v1c")
PAIRS=(("raw","v1c"),("raw","ema"),("ema","v1c"))


def ema_check(raw,used):
    state=raw[0].astype("f");m=0.
    for i,x in enumerate(raw):
        if i:state=.25*x.astype("f")+.75*state
        m=max(m,float(np.max(abs(state.astype("f2").astype("f")-used[i].astype("f")))))
    return m


def run(root,partial):
    spec=json.loads((root/"protocol.json").read_text());rows=[];results=[];refs={};cache=root/"score_cache";cache.mkdir(exist_ok=True)
    for seed in spec["seeds"]:
        eq=[]
        for mode in MODES:
            tag=f"{mode}_{seed}";lock=root/"locks"/(tag+".json")
            receipt=root/"models"/(tag+".json")
            if not lock.exists()or not receipt.exists():continue
            cert=json.loads(lock.read_text());frozen=json.loads(receipt.read_text())
            assert cert["weights"][tag]==frozen["weights"] and cert["protocol"]==digest(root/"protocol.json")
            weight=root/"models"/(tag+".pt")
            if weight.exists():assert digest(weight)==frozen["weights"]
            refs[tag]=(frozen["weights"],digest(lock));eq.append(tuple(frozen[k]for k in ("initial_parameters","batch_schedule","params","steps")))
        assert len(set(eq))<=1
    for c in spec["cases"]:
        for s in spec["seeds"]:
            arrays={}
            for mode in MODES:
                tag=f"{mode}_{s}";p=root/"native"/f"{c['suite']}_t{c['task']:02d}_i{c['init']:02d}_{tag}.npz"
                if not p.exists():
                    if not partial:raise FileNotFoundError(p)
                    continue
                memo=cache/(p.stem+".json")
                if memo.exists():r=json.loads(memo.read_text())
                else:
                    r=one(p)
                    if mode=="ema":
                        with np.load(p)as m:r["filter_max_abs"]=ema_check(m["z"],m["visual_consumed"])
                        assert r["filter_max_abs"]==0
                    memo.write_text(json.dumps(r))
                assert (r["weight"],r["lock"])==refs[tag];rows.append(r)
                with np.load(p)as f:arrays[mode]={k:f[k]for k in("a","q","img","start")}
            for a,b in PAIRS:
                if a in arrays and b in arrays:results.append(dict(**c,seed=s,a=a,b=b,**compare(arrays[a],arrays[b])))
    n=len(spec["cases"])*len(spec["seeds"])*len(MODES)
    if not partial:assert n==len(rows)
    mismatches=[v for v in results if not(v["start_equal"]and v["shared_prefix_q_equal"]and v["shared_prefix_front_equal"])]
    summary={}
    for dom in ("all","familiar","unseen","spatial","object","goal","10"):
        sub=[r for r in rows if dom=="all"or dom in(r["exposure"],r["suite"])];pairs=[]
        for a,b in PAIRS:
            exclude={(r["suite"],r["task"],r["init"],r["seed"])for r in mismatches if r["a"]==a and r["b"]==b}
            exact=[r for r in sub if (r["suite"],r["task"],r["init"],r["seed"])not in exclude]
            for m in ("success","lift","grasp"):
                p=paired(sub,a,b,m,m!="success")
                if p:pairs.append(dict(full=p,exact_prefix=paired(exact,a,b,m,m!="success")))
        summary[dom]=dict(arms={k:rates([r for r in sub if r["kind"]==k])for k in MODES},paired=pairs)
    data=dict(expected=n,observed=len(rows),complete=(n==len(rows)),groups=summary,physical_pairs=len(results),predivergence_failures=mismatches,provenance=refs,
              camera=json.loads((root/"camera_parity.json").read_text())if (root/"camera_parity.json").exists()else None)
    for name,obj in (("scores.json",data),("rows.json",rows),("prefixes.json",results)):
        p=root/name;temp=p.with_suffix(".new");temp.write_text(json.dumps(obj,indent=2));temp.replace(p)
    print(len(rows),"/",n,"native rollouts;",len(results)-len(mismatches),"/",len(results),"identical command prefixes",flush=True)
    return data


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("--partial",action="store_true");a=p.parse_args();run(a.root,a.partial)
