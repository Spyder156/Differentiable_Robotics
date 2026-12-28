"""Supplementary paired clock, material-field attribution and event-timing comparisons."""
from pathlib import Path
import json
import numpy as np

def read(p):return json.loads(p.read_text())
def extra(r,pair,summary,native):
    output={};mat=r/"material";con=mat/"confirmation"
    if (con/"complete.json").exists():
        rows=read(con/"protocol.json")["rows"];panels={}
        for suite in ("all","10","90"):
            selected=[q for q in rows if suite=="all" or q["suite"]==suite];eligible=len(selected)
            with np.load(con/"frozen_11.npz") as zz:
                selected=[q for q in selected if ((zz[q["key"]+"_dt"]==8)&(zz[q["key"]+"_n_moving"]>0)).any()]
            groups=[q["task_group"] for q in selected]
            vals={}
            for arm in ["frozen","fixed_address","image_transport","frozen_measured","measured_transport"]:
                seeds=[]
                for s in (11,22,33):
                    entries=[]
                    with np.load(con/f"{arm}_{s}.npz") as z:
                        for q in selected:
                            k=q["key"];h=z[k+"_dt"];keep=(h==8)&(z[k+"_n_moving"]>0)
                            v=z[k+"_true_proposal"][keep].mean(0)
                            entries.append([v[0],v[1],v[2],1-v[3]/max(v[4],1e-8),v[7],v[8]])
                    seeds.append(entries)
                vals[arm]=np.mean(seeds,0)
            panels[suite]=pair(dict(eligible=eligible,defined_moving=len(selected),columns=["moving EPE px","stationary-field reference px","static region EPE px","future visual R2","inverse hand mm","inverse jaw mm"]),vals,groups,"frozen_measured")
        output["fresh_material_attribution"]=panels
    ev=r/"event_null"
    if (ev/"complete.json").exists():
        panels={}
        for window in ("exact","advance_two","symmetric_two"):
            vals={}
            for arm in ["original","attention","attention_physical","displacement","observer"]:
                sims=[]
                for s in (11,22,33):
                    with np.load(ev/f"{arm}_{s}.npz") as z:
                        ids=np.array([e["task"] for e in read(r/"event_timing"/f"{arm}_{s}.json")["rows"]["unseen"]]);groups=np.unique(ids)
                        out=[]
                        for j in groups:
                            v=[]
                            for what in ("head","observed_previous","phase_null"):
                                c=z["unseen_"+window+"_"+what][ids==j].sum(0);v.append((2*c[:,0]/np.maximum(1,c[:,1]+c[:,2])).mean())
                            ap=z["unseen_signed_ap"];info=ap[ap[:,0]==j][0];v.extend([info[1:3].mean(),info[3:5].mean()]);out.append(v)
                    sims.append(out)
                vals[arm]=np.mean(sims,0)
            panels[window]=pair(dict(columns=["balanced trained F1","known previous-switch F1","matched circular-shift null F1","exact switch macro AP","macro positive prevalence"]),vals,groups,"original")
        output["advance_events"]=panels
    clock=r/"recorded_clock"
    if (clock/"demo_audit/complete.json").exists():
        vals={};models=["original","attention_physical","displacement","observer"]
        for arm in models:
            for convention,folder in (("nominal",r),("recorded",clock)):
                sims=[]
                for s in (11,22,33):
                    d=read(folder/"demo_audit"/f"{arm}_{s}.json")["results"]["unseen"]["mixed"];g=sorted(d)
                    sims.append([[d[q]["arm"],d[q]["grip"],d[q]["forward_visual_R2"][-1],d[q]["forward_eef_mm"][-1],d[q]["forward_jaw_mm"][-1]] for q in g])
                vals[arm+"_"+convention]=np.mean(sims,0)
        output["recorded_demo_time"]={arm:pair(dict(columns=["standardized arm MAE","command sign accuracy","future camera R2","future hand mm","future jaw mm"]),{m:vals[arm+"_"+m] for m in ("nominal","recorded")},g,"nominal") for arm in models}
    if (clock/"servo/source_lock_11.json").exists():
        plan=read(clock/"servo/protocol.json");cases={}
        n=native(clock/"servo",clock/"servo",plan["test_arms"],case_values=cases)
        if n:
            output["recorded_native_clock"]=n
            groups=[c["suite"]+"/"+str(c["task"]) for c in plan["cases"] for _ in c["goals"]]
            output["recorded_native_change"]={arm:summary(cases["recorded_"+arm]-cases["nominal_"+arm],groups) for arm in ("original","attention_physical","displacement","observer")}
    crossing=clock/"same_weight_clock.json"
    if crossing.exists():
        c=read(crossing);panels={}
        for arm in ("original","attention_physical","displacement","observer"):
            values={}
            for fitted in ("nominal","recorded"):
                for measured in ("nominal","recorded"):
                    key=fitted+"_fit_"+measured+"_input"
                    trials=[c["cells"][f"{arm}_{s}_{fitted}_{measured}"] for s in (11,22,33)]
                    groups=[x[0] for x in trials[0]]
                    assert all([x[0] for x in trial]==groups for trial in trials)
                    values[key]=np.mean([np.array([x[1:] for x in trial]) for trial in trials],axis=0)
            panels[arm]=pair(dict(columns=c["variables"][1:]),values,groups,"nominal_fit_nominal_input")
        output["recorded_clock_crossover"]=panels
    return output
