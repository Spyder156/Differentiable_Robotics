"""Pair the released motor and compact ACT under their shared physical affordance."""
import json
import sys
from pathlib import Path
import numpy as np


def paired(rows, side_a, side_b):
    ds=np.asarray([int(r["goals"][side_a])-int(r["goals"][side_b]) for r in rows])
    names=sorted({r["task"] for r in rows})
    values=np.array([ds[[r["task"]==t for r in rows]].mean() for t in names])
    distribution=np.random.default_rng(55631).choice(values,(20000,len(values))).mean(1)
    return dict(a=side_a,b=side_b,wins=int((ds>0).sum()),losses=int((ds<0).sum()),net_pp=100*float(ds.mean()),
                task_interval_pp=(100*np.quantile(distribution,[.025,.975])).tolist())


def main(base):
    p=base/"foundation"
    spec=json.loads((p/"protocol.json").read_text())
    assert (base/"analysis/native_test.json").exists(),"Wait for blinded ACT choices and released native evaluation."
    if (base/"transfer/protocol.json").exists():
        assert (base/"transfer/decision_lock.json").exists(),"Cross-motor test choices must be sealed before scoring the released motor."
    if (base/"curvature/protocol.json").exists():
        assert (base/"curvature/decision_lock.json").exists(),"Seal full-curvature decisions before opening released-model goals."
    rows=[]
    for r in spec["cases"]:
        case=r["id"];folder=base/"native/test/sealed"
        record=dict(id=case,task=r["task_name"],mode=r["mode"],init=r["init"],goals={},calls={},start={})
        with np.load(folder/(case+"_carry.npz")) as f:
            act_initial=str(f["initial"])
            act_parts=[str(f[k][0])for k in ("physics","front_hash","wrist_hash","q_hash")]
            record["act_early"]=int(f["early"]);record["act_late"]=int(f["late"])
        for method in ("carry","early_retry","late_retry"):
            with np.load(folder/(case+"_"+method+".npz")) as f:
                record["goals"]["act_"+method]=int(f["success"])
                record["calls"]["act_"+method]=len(f["launch"])
        common=None
        for arm in spec["arms"]:
            with np.load(p/"results"/(case+"_"+arm+".npz")) as f:
                n=int(f["steps"]);actions=f["a"];launch=f["launch"];plans=f["plans"]
                assert len(actions)==n
                record["goals"][arm]=int(f["success"]);record["calls"][arm]=len(launch)
                record["start"][arm]=list(np.asarray(f["initial_parts"])==act_parts)
                if arm=="carry10":
                    common={k:f[k] for k in ("initial","initial_parts","plans","physical","front","wrist_hash","qs","a")}
                    record["pi_early"]=int(f["early"]);record["pi_late"]=int(f["late"])
                    record["matching_initial_digest"]=str(f["initial"])==act_initial
                    record["shared_prefix"]={}
                assert str(f["initial"])==str(common["initial"])
                if arm in ("carry10","carry5"):
                    age=np.searchsorted(launch,np.arange(n),side="right")-1
                    assert np.array_equal(actions,plans[age,np.arange(n)-launch[age]])
                    if arm=="carry5":assert np.array_equal(plans[0],common["plans"][0])
                else:
                    fork=int(f["fork"])
                    upto=fork if fork>=0 else n
                    assert np.array_equal(actions[:upto],common["a"][:upto])
                    record["shared_prefix"][arm]={k:int((f[k][:upto+1]!=common[k][:upto+1]).sum())
                               for k in ("physical","front","wrist_hash","qs")}
                    if fork>=0:assert np.all(actions[fork:min(fork+8,n),6]==-1)
        record["start"]={k:[bool(x) for x in v]for k,v in record["start"].items()}
        rows.append(record)
    panels={}
    subsets={"all":rows,"first_18":[r for r in rows if r["id"] in spec["first_panel"]],
             "nominal":[r for r in rows if r["mode"]=="nominal"],"disturbed":[r for r in rows if r["mode"]!="nominal"]}
    for key,subset in subsets.items():
        scores={a:sum(r["goals"][a] for r in subset)for a in rows[0]["goals"]}
        panels[key]=dict(n=len(subset),goals=scores,calls={a:sum(r["calls"][a] for r in subset) for a in rows[0]["calls"]},
             comparisons=[paired(subset,a,b)for a,b in (("carry10","act_carry"),("early_retry10","act_early_retry"),
                 ("late_retry10","act_late_retry"),("carry5","carry10"),("early_retry10","carry10"),("late_retry10","carry10"))])
    out=dict(panels=panels,rows=rows,exact_initial=sum(r["matching_initial_digest"]for r in rows),
             component_match=dict(zip(("physics","exterior","wrist","robot_state"),np.sum([r["start"]["carry10"]for r in rows],axis=0).astype(int).tolist())))
    (p/"summary.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(dict(scores=panels["all"]["goals"],initials=out["component_match"])))


if __name__=="__main__":main(Path(sys.argv[1]))
