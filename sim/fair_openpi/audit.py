"""Check physical decisions, ordered predictions and optimizer exposure in the scaled upstream study."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def audit(root):
    results={}
    draws=defaultdict(set);initial=defaultdict(set)
    for path in (root/"runs").glob("*/step*.json"):
        r=json.loads(path.read_text());key=f"{r['seed']}/{r['steps']}"
        draws[key].add(r["draw_sha"]);initial[key].add(r["initial_sha"])
    assert all(len(x)==1 for x in draws.values()) and all(len(x)==1 for x in initial.values())
    for folder in sorted((root/"native").glob("step*_seed*")):
        step=int(folder.name.split("_")[0][4:]);seed=int(folder.name.split("seed")[-1])
        rows=defaultdict(dict);groups=defaultdict(lambda:dict(n=0,goals=0,calls=0,steps=0));cache={}
        for path in folder.glob("*.npz"):
            with np.load(path) as z:
                mode=str(z["mode"]);rule=str(z["rule"]);c=json.loads(str(z["case"]))
                r=cache.setdefault(mode,json.loads((root/"runs"/f"{mode}_{seed}"/f"step{step}.json").read_text()))
                a=z["a"];s=z["start"];n=len(a)
                assert str(z["model_sha"])==r["sha256"] and n==int(z["steps"]) and s[0]==0
                owner=np.searchsorted(s,np.arange(n),side="right")-1;age=np.arange(n)-s[owner]
                assert np.array_equal(a,z["plans"][owner,age]) and age.max()<10
                if mode in ("stock","stock_matched","mixed_fixed") or rule=="at8":
                    assert np.array_equal(s,np.arange(0,n,8))
                elif rule=="donor":
                    peer=folder/f"{c['donor']}_{mode}_live.npz"
                    assert hashlib.sha256(peer.read_bytes()).hexdigest()==str(z["donor_sha"])
                    with np.load(peer) as other:gaps=np.diff(other["start"])
                    assert np.array_equal(np.diff(s),np.resize(gaps,len(s)-1))
                else:
                    elapsed=np.r_[0,age[:-1]+1];scores=z["scores"];eligible=(elapsed>=3)&(elapsed<10)
                    assert np.array_equal(s,np.flatnonzero((np.arange(n)==0)|(elapsed==10)|(eligible&(scores>r["source"]["threshold"]))))
                end=int(z["success"]);arm=mode+"_"+rule
                rows[c["id"]][arm]=dict(goal=end,calls=len(s),steps=n,initial=z["initial"].tolist(),cohort=c["exposure"])
                group=groups[("stress" if c["dy"] else "nominal")+"/"+arm]
                group["n"]+=1;group["goals"]+=end;group["calls"]+=len(s);group["steps"]+=n
        within={}
        for tag in ("stock_live","stock_matched_live","mixed_fixed_live","direct_live","turn_at8","turn_donor"):
            paired=[(rs["turn_live"],rs[tag]) for case,rs in rows.items() if "_nominal" in case and tag in rs and "turn_live" in rs]
            delta=[a["goal"]-b["goal"] for a,b in paired]
            within[tag]=dict(n=len(delta),only_turn=delta.count(1),only_other=delta.count(-1),
                             exact_reset=sum(a["initial"]==b["initial"] for a,b in paired))
        results[folder.name]=dict(groups=dict(groups),paired=within,cases=rows)
    evidence=dict(checkpoint_draws={k:next(iter(v)) for k,v in draws.items()},initial_states={k:next(iter(v)) for k,v in initial.items()},
                  panels=results)
    tmp=root/"audited.part";tmp.write_text(json.dumps(evidence,indent=2)+"\n");tmp.replace(root/"audited.json")
    return evidence


if __name__=="__main__":
    import sys
    audit(Path(sys.argv[1]))

