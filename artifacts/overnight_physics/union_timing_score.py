"""Compare the unified timing models on reused static and newly acquired late-disturbance trees."""
import argparse
import os
from pathlib import Path
import json

import numpy as np

from timing_tree_score import BRANCHES,MODELS,summarize,verify_prefix
from third_recovery_score import film,read,save,sha


def validate(v):
    assert set(v["choices"])==set(v["early_utilities"])==set(v["late_utilities"])==set(MODELS)
    for m in MODELS:
        a=v["early_utilities"][m];b=v["late_utilities"][m]
        assert np.isfinite(a) and np.isfinite(b)
        assert v["choices"][m]==("early_retry" if a>0 else "late_retry" if b>0 else "carry")


def run(study):
    base=study/"encoder_ablation";old=base/"recovery_timing";root=base/"recovery_surprise"
    model=base/"sensor_readout/timing_union"
    lock=read(model/"decision_lock.json");pred=model/"decisions.json"
    assert lock["decisions_sha256"]==sha(pred) and lock["weight_lock_sha256"]==sha(model/"weight_lock.json")
    assert (root/"union_goals.json").is_file()
    outcomes=read(root/"union_goals.json")
    predicts={r["id"]:r for r in read(pred)["rows"]}
    assert len(predicts)==len(outcomes)==90 and set(predicts)==set(outcomes)
    for v in predicts.values():validate(v)
    media=root/"reader/frames";media.mkdir(parents=True,exist_ok=True)
    rows=[];sources={};common_inputs=[]
    for v in read(old/"case_records.json"):
        key=v["id"];p=predicts[key]
        for branch in BRANCHES:
            assert v["outcomes"][branch]==bool(outcomes[key][branch])
            for view in ("rgb","wrist"):
                file=Path(v["movies"][branch][view]).name
                dst=media/file;origin=old/"reader/frames"/file
                if not dst.exists():os.link(origin,dst)
                else:assert dst.samefile(origin) or sha(dst)==sha(origin)
        rows.append({**v,"early_utilities":p["early_utilities"],"late_utilities":p["late_utilities"],"choices":p["choices"]})
    stable_rows=len(rows);assert stable_rows==54
    nominal={(r["task_name"],r["init"]):r for r in rows if r["mode"]=="nominal"}
    new=[json.loads(l) for l in (root/"cases.jsonl").read_text().splitlines()]
    cases=[c for c in new if c["split"]=="test"];assert len(cases)==36
    for c in cases:
        key=c["id"];p=predicts[key]
        with np.load(root/"early/exposed"/(key+".npz")) as early,np.load(root/"late/exposed"/(key+".npz")) as late:
            e=int(early["decision"]);l=int(late["decision"]);words=str(early["instruction"])
            peer=nominal[c["task_name"],c["init"]]
            with np.load(base/"recovery_early/exposed"/(peer["id"]+".npz")) as twin:
                same={s:bool(np.array_equal(early[s],twin[s])) for s in ("rgb","wrist","q","prev","ticks","instruction")}
        delta={m:abs(p["early_utilities"][m]-predicts[peer["id"]]["early_utilities"][m]) for m in MODELS}
        agree={m:bool((p["early_utilities"][m]>0)==(predicts[peer["id"]]["early_utilities"][m]>0)) for m in MODELS}
        common_inputs.append(dict(id=key,nominal=peer["id"],same=same,abs_early_utility_difference=delta,early_decision_agrees=agree))
        paths=[root/"test/branches"/(key+"_"+branch+".npz") for branch in BRANCHES]
        for path in paths:sources[str(path.relative_to(root))]=sha(path)
        with np.load(paths[0]) as a,np.load(paths[1]) as b,np.load(paths[2]) as z:
            verify_prefix(a,b,e);verify_prefix(a,z,l)
            assert int(b["started"])==e and int(z["started"])==l and int(a["started"])==-1
            native={n:bool(v["goal"]) for n,v in zip(BRANCHES,(a,b,z))}
            assert all(native[n]==bool(outcomes[key][n]) for n in BRANCHES)
            movies={n:film(v,key,n,media) for n,v in zip(BRANCHES,(a,b,z))}
        rows.append({**c,"instruction":words,"t_early":e,"t_late":l,"outcomes":native,"movies":movies,
                     "early_utilities":p["early_utilities"],"late_utilities":p["late_utilities"],"choices":p["choices"]})
    dynamic=rows[stable_rows:]
    source_out=read(old/"calibration_goals.json") | read(root/"calibration_goals.json")
    assert len(source_out)==60
    results=dict(histories=len(rows),futures=3*len(rows),stable_histories_reused=stable_rows,
        new_test_histories=len(dynamic),additional_native_futures=len(dynamic)*3,
        model_lock_sha256=sha(model/"decision_lock.json"),prior_native_reconstruction=sha(old/"verified_native_digests.json"),
        calibration_unique_late=sum(int(v["late_retry"] and not (v["early_retry"] or v["carry"])) for v in source_out.values()),
        early_sensor_equality=dict(pairs=len(common_inputs),exact=sum(all(a["same"].values()) for a in common_inputs),
            same_sign_on_exact={m:sum(all(a["same"].values()) and a["early_decision_agrees"][m] for a in common_inputs) for m in MODELS},
            maximum_score_gap_on_exact={m:max((a["abs_early_utility_difference"][m] for a in common_inputs if all(a["same"].values())),default=None) for m in MODELS}),
        groups=summarize(rows),new_disturbances=summarize(dynamic),reused_conditions=summarize(rows[:stable_rows]))
    save(root/"case_records.json",rows);save(root/"independent_scores.json",results)
    save(root/"verified_native_digests.json",sources);save(root/"causal_siblings.json",common_inputs)
    data=dict(rows=rows,result=results)
    template=Path(__file__).with_name("timing_tree_view.html").read_text()
    (root/"reader/index.html").write_text(template.replace("/*DATA*/null",json.dumps(data,separators=(",",":")).replace("</","<\\/")))
    print(json.dumps(results["groups"]["all"]["primary"],indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("study",type=Path);run(p.parse_args().study)

