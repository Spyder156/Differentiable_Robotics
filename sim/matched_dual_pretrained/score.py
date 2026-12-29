"""Reconstruct native plans and pair the completed public-checkpoint comparisons."""
import argparse
import json
from pathlib import Path

import numpy as np

MODES=("stock","fixed","direct","turn")
SUITES=("spatial","object","goal","10")


def trial(path):
    with np.load(path) as d:
        plan,ticks,a=d["plans"],d["launch"],d["a"]
        n=int(d["steps"]);mode=str(d["mode"])
        assert len(a)==n==len(d["q"])-1
        selected=np.searchsorted(ticks,np.arange(n),side="right")-1
        cursor=np.arange(n)-ticks[selected]
        assert (cursor>=0).all() and (cursor<10).all()
        assert np.array_equal(plan[selected,cursor],a)
        age=[]
        for start in range(0,n,16):
            block=ticks[(ticks>=start)&(ticks<start+16)]-start
            assert block[0]==0 and len(block)<=2
            if start+16<=n:assert len(block)==2
            if len(block)>1:
                assert block[1] in ((8,) if mode in ("stock","fixed") else (6,8,10))
                age.append(int(block[1]))
        key=str(d["suite"])+"_"+str(int(d["task"])).zfill(2)+"_"+str(int(d["layout"]))
        return dict(case=key,mode=mode,success=int(d["success"]),steps=n,calls=len(ticks),
                    ages=age,initial=d["initial"].tolist(),instruction=str(d["instruction"]),filename=path.name)


def score(root):
    rows=[trial(p) for p in sorted((root/"trials").glob("*.npz"))]
    indexed={(r["case"],r["mode"]):r for r in rows}
    roster=[f"{s}_{i:02}_12" for i in (0,4,1,2,3,5,6,7,8,9) for s in SUITES]
    cases=[c for c in roster if all((c,m) in indexed for m in MODES)]
    panels={}
    for panel,ids in (("all",cases),("first_eight",[c for c in roster[:8] if c in cases]),
                      ("short",[c for c in cases if not c.startswith("10_")]),
                      ("long",[c for c in cases if c.startswith("10_")])):
        methods={}
        for m in MODES:
            selected=[indexed[c,m] for c in ids]
            timing=[v for r in selected for v in r["ages"]]
            methods[m]=dict(n=len(ids),goals=sum(r["success"] for r in selected),
                            calls=sum(r["calls"] for r in selected),steps=sum(r["steps"] for r in selected),
                            ages={str(age):timing.count(age) for age in (6,8,10)})
        comparisons={}
        for left,right in (("turn","direct"),("turn","fixed"),("turn","stock"),("direct","fixed"),("fixed","stock")):
            delta=np.array([indexed[c,left]["success"]-indexed[c,right]["success"] for c in ids])
            comparisons[left+"_vs_"+right]=dict(gained=int((delta>0).sum()),lost=int((delta<0).sum()))
        panels[panel]=dict(n=len(ids),outcomes=methods,paired=comparisons)
    for c in cases:
        assert len({tuple(indexed[c,m]["initial"]) for m in MODES})==1
    data=dict(panels=panels,fully_paired=cases,total_native_files=len(rows),rows=rows,
              audited_actions=sum(r["steps"] for r in rows),audited_calls=sum(r["calls"] for r in rows))
    p=root/"native_scores.json";tmp=p.with_suffix(".part");tmp.write_text(json.dumps(data,indent=2)+"\n");tmp.replace(p)
    return data


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path)
    s=score(p.parse_args().root);print(s["panels"]["all"])
