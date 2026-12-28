"""Verify frozen weight linkage, identical physical starts, and command prefixes at first divergence."""
from pathlib import Path
import argparse,itertools,json,hashlib
import numpy as np
from measure import paired,rates,one

CONTRASTS=(("causal","bidi"),("gru","causal"),("gru","bidi"),("bidi","goal_memory"),("goal_memory","correspond"),("correspond","binding"),("binding","binding_state"),("binding_state","binding_action"))


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        while block:=f.read(2**20):h.update(block)
    return h.hexdigest()


def compare(a,b):
    n=min(len(a["a"]),len(b["a"]));unequal=np.any(a["a"][:n]!=b["a"][:n],axis=1)
    j=int(np.argmax(unequal))if unequal.any()else n
    upto=min(n,j+1)
    changed_arm=bool(j<n and np.any(a["a"][j,:6]!=b["a"][j,:6]));changed_jaw=bool(j<n and a["a"][j,6]!=b["a"][j,6])
    return dict(identical_joint_commands=j,arrived_inputs=upto,start_equal=bool(np.array_equal(a["start"],b["start"])),
                full_reset_equal=bool(a["start"][0]==b["start"][0]),front_reset_equal=bool(a["start"][1]==b["start"][1]),
                wrist_reset_equal=bool(a["start"][2]==b["start"][2]),proprio_reset_equal=bool(a["start"][3]==b["start"][3]),
                shared_prefix_front_equal=bool(np.array_equal(a["img"][:upto],b["img"][:upto])),
                shared_prefix_q_equal=bool(np.array_equal(a["q"][:upto],b["q"][:upto])),
                first_disagreement=("arm+jaw" if changed_arm and changed_jaw else "arm" if changed_arm else "jaw" if changed_jaw else "no different command"))


def audit(root,compact=False,partial=False):
    study=root/"camera_study"if compact else root;spec=json.loads((study/"protocol.json").read_text());rows=[]
    kinds=spec["actors"]if compact else spec["variants"];pairs=(("frozen_full","original_cells"),("frozen_full","learned_cells"),("original_cells","learned_cells"))if compact else CONTRASTS
    cache=study/"score_cache";cache.mkdir(exist_ok=True)
    locks={};weightrefs={}
    for tag in kinds:
        for s in spec["seeds"]:
            name=f"{tag}_{s}";p=(root/"models"/f"causal_{s}.pt")if tag=="frozen_full"else study/"models"/(name+".pt")
            lp=study/"locks"/("seed"+str(s)+".json"if compact else name+".json")
            if p.exists()and lp.exists():
                lock=json.loads(lp.read_text());val=digest(p);assert val==lock["weights"][tag if compact else name]
                weightrefs[name]=val;locks[name]=digest(lp)
    reports=[]
    for c in spec["cases"]:
        for s in spec["seeds"]:
            arrays={}
            for k in kinds:
                tag=f"{k}_{s}";prefix=f"{c['suite']}_t{c['task']:02d}_i{c['init']:02d}_{tag}";path=study/"native"/(prefix+".npz")
                if not path.exists():
                    if not partial:raise FileNotFoundError(path)
                    continue
                meta=cache/(prefix+".json");row=json.loads(meta.read_text())if meta.exists()else one(path)
                assert row["weight"]==weightrefs[tag] and row["lock"]==locks[tag],tag
                with np.load(path)as f:arrays[k]={key:f[key]for key in ("a","q","img","start")}
                rows.append(row)
            for a,b in pairs:
                if a in arrays and b in arrays:reports.append(dict(**c,seed=s,a=a,b=b,**compare(arrays[a],arrays[b])))
    exact=[r for r in reports if r["start_equal"]and r["shared_prefix_q_equal"]and r["shared_prefix_front_equal"]]
    summary=dict(episodes=len(rows),comparisons=len(reports),strict_exact=len(exact),mismatches=[r for r in reports if r not in exact],weights=weightrefs,
                 all=reports,score_groups={pop:{k:rates([r for r in rows if r["kind"]==k and(pop=="all"or r["exposure"]==pop)])for k in kinds}for pop in ("all","familiar","unseen")})
    summaries={}
    for dom in ("all","familiar","unseen"):
        sub=[r for r in rows if dom=="all"or r["exposure"]==dom];tab=[]
        for k,l in pairs:
            keys={(c["suite"],c["task"],c["init"],c["seed"])for c in exact if c["a"]==k and c["b"]==l}
            ok=[r for r in sub if(r["suite"],r["task"],r["init"],r["seed"])in keys]
            for field in ("success","lift"):
                tab.append(dict(pair=[k,l],metric=field,primary=paired(sub,k,l,field,field=="lift"),identical_inputs=paired(ok,k,l,field,field=="lift")))
        summaries[dom]=tab
    summary["contrasts"]=summaries
    out=study/"prefix_audit.json";tmp=out.with_suffix(".part");tmp.write_text(json.dumps(summary,indent=2));tmp.replace(out)
    print("Verified weighted native episodes",len(rows),"strict prefixes",len(exact),"of",len(reports),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("--compact",action="store_true");p.add_argument("--partial",action="store_true");a=p.parse_args();audit(a.root,a.compact,a.partial)
