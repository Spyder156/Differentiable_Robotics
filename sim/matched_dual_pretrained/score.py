"""Reconstruct native plans and pair the completed public-checkpoint comparisons."""
import argparse
import json
from pathlib import Path

import numpy as np

MODES=("stock","fixed","direct","turn")
SUITES=("spatial","object","goal","10")


def trial(path,schedules=None):
    with np.load(path) as d:
        plan,ticks,a=d["plans"],d["launch"],d["a"]
        n=int(d["steps"]);mode=str(d["mode"])
        assert len(a)==n==len(d["q"])-1
        selected=np.searchsorted(ticks,np.arange(n),side="right")-1
        cursor=np.arange(n)-ticks[selected]
        assert (cursor>=0).all() and (cursor<10).all()
        assert np.array_equal(plan[selected,cursor],a)
        source_clock = mode.endswith("_instruction") or mode.endswith("_global")
        fixed = mode in ("stock","fixed") or mode.endswith("_at8")
        triggered=[]
        for when,raw,ask in d["scores"]:
            phase=int(when)%16
            if phase==0:expected=True
            elif fixed:expected=phase==8
            elif source_clock:
                kind,rule=mode.split("_")
                source=schedules[kind]
                instruction=str(d["instruction"]).lower().replace("_"," ").strip()
                chosen=source["instructions"].get(instruction,source["global_age"]) if rule=="instruction" else source["global_age"]
                expected=phase==chosen
            else:expected=phase==10 or raw>0
            assert bool(ask)==expected,(path,when,ask,expected)
            if ask:triggered.append(int(when))
        assert triggered==ticks.tolist(),path
        age=[]
        for start in range(0,n,16):
            block=ticks[(ticks>=start)&(ticks<start+16)]-start
            assert block[0]==0 and len(block)<=2
            if start+16<=n:assert len(block)==2
            if len(block)>1:
                assert block[1] in ((8,) if fixed else (6,8,10))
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
    schedules=json.loads((root/"training_schedules.json").read_text()) if (root/"training_schedules.json").exists() else {}
    extras={}
    for panel,names in (("crossover",("turn_at8","direct_at8","stock_turn","stock_direct")),
                        ("friction",MODES),("lookup",("turn_instruction","direct_instruction","turn_global","direct_global"))):
        extra=[trial(p,schedules) for p in sorted((root/panel).glob("*.npz"))]
        mapping={(r["case"],r["mode"]):r for r in extra}
        full=[c for c in cases if all((c,m) in mapping for m in names)]
        if panel=="friction":
            for c in full:
                with np.load(root/panel/(c+"_stock.npz")) as stored:
                    assert float(stored["friction"])==.25 and int(stored["modified_geoms"])>0
        matches={}
        for m in names:
            original=(m.split("_")[0] if "_" in m else m)
            for compare_with in sorted(set((original,"fixed","stock","turn","direct"))):
                delta=np.asarray([mapping[c,m]["success"]-indexed[c,compare_with]["success"] for c in full])
                matches[m+"_vs_nominal_"+compare_with]=dict(gained=int((delta>0).sum()),lost=int((delta<0).sum()))
        for c in full:
            assert len({tuple(mapping[c,m]["initial"]) for m in names})==1
            assert tuple(mapping[c,names[0]]["initial"])==tuple(indexed[c,"stock"]["initial"])
        extras[panel]=dict(n=len(full),cases=full,goals={m:sum(mapping[c,m]["success"] for c in full) for m in names},
                            nominal={m:sum(indexed[c,m]["success"] for c in full) for m in MODES},comparisons=matches,
                            files=len(extra),controls=sum(r["steps"] for r in extra))
    common=[]
    for case in extras["crossover"]["cases"]:
        with np.load(root/"crossover"/(case+"_stock_turn.npz")) as turn, np.load(root/"crossover"/(case+"_stock_direct.npz")) as direct:
            horizon=min(int(turn["steps"]),int(direct["steps"]))
            different=set(turn["launch"])^set(direct["launch"])
            cut=min((int(t) for t in different if t<horizon),default=horizon)
            same_controls=np.array_equal(turn["a"][:cut],direct["a"][:cut])
            same_sensors=all(np.array_equal(turn[k][:cut+1],direct[k][:cut+1])
                             for k in ("q","physics","camera_hash","wrist_hash"))
            common.append(dict(case=case,identical_until_cut=bool(same_controls and same_sensors),
                               common_ticks=cut,geometric=int(turn["success"]),direct=int(direct["success"])))
    extras["crossover"]["same_stock_motor"]=dict(
        cases=common,exact_prefixes=sum(r["identical_until_cut"] for r in common),
        geometry_only=sum(r["geometric"]>r["direct"] for r in common),
        direct_only=sum(r["geometric"]<r["direct"] for r in common))
    data["additional"]=extras
    p=root/"native_scores.json";tmp=p.with_suffix(".part");tmp.write_text(json.dumps(data,indent=2)+"\n");tmp.replace(p)
    return data


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path)
    s=score(p.parse_args().root);print(s["panels"]["all"])
