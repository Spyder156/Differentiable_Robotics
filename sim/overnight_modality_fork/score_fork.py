"""Independently score the matched physical futures and split modality contributions."""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"overnight_recovery_credit"))
from prepare import sha,save


def run(root):
    mul=root/"modality_fork";d=json.loads((mul/"predictions.json").read_text())
    old=json.loads((root/"recovery_credit/goals.json").read_text());new=json.loads((root/"recovery_replication/native_goals.json").read_text())
    assert (root/"recovery_replication/verified.json").exists() and not set(old)&set(new)
    ref=old|new
    truth=np.array([[ref[k]["carry"],ref[k]["decision"]] for k in d["ids"]],int)
    assert len(truth)==270 and d["shared_ticks_commands_language"]==270
    rows=d["rows"]; idx=np.arange(len(rows));nom=np.asarray(d["nominal_index"]);perturbed=idx!=nom
    all_results={};meta={};transplants={}
    for model,records in d["models"].items():
        y={k:np.mean(v,axis=0) for k,v in records.items()};c={k:v>0 for k,v in y.items()}
        assert all(np.allclose(v[~perturbed],y["actual"][~perturbed],atol=2e-5) for v in y.values())
        vision=.5*((y["video_only"]-y["nominal"])+(y["actual"]-y["robot_only"]))
        robot=.5*((y["robot_only"]-y["nominal"])+(y["actual"]-y["video_only"]))
        joint=y["actual"]-y["video_only"]-y["robot_only"]+y["nominal"]
        assert np.allclose(vision+robot,y["actual"]-y["nominal"],atol=1e-10)
        meta[model]=dict(nominal_scene_conditions=int((~perturbed).sum()),max_numerical_nominal_drift=float(np.max(abs(y["nominal"]-y["actual"][nom]))))
        assert meta[model]["max_numerical_nominal_drift"]<.0002
        transplants[model]={"vision":vision.tolist(),"robot":robot.tolist(),"interaction":joint.tolist()}
        all_results[model]={}
        for cohort,co in (("original",idx<180),("fresh",idx>=180)):
            for split,mask in (("all",co),("heldout",co&np.asarray([r["heldout"] for r in rows]))):
                g=all_results[model][cohort+"/"+split]={};outcomes={}
                for k,call in c.items():
                    goals=np.where(call,truth[:,1],truth[:,0])
                    outcomes[k]=dict(goals=int(goals[mask].sum()),n=int(mask.sum()),calls=int(call[mask].sum()),
                       rescues=int(((goals>truth[:,0])&mask).sum()),spoils=int(((goals<truth[:,0])&mask).sum()),
                       changed_calls_vs_actual=int(((call!=c["actual"])&mask).sum()))
                g["outcomes"]=outcomes;g["sensitivity"]={}
                for mode in ("all","offset_far","offset_near","slick","slip"):
                    part=mask&perturbed
                    if mode!="all":part=part&np.array([r["mode"]==mode for r in rows])
                    if part.any():g["sensitivity"][mode]=dict(n=int(part.sum()),mean_absolute_vision=float(np.abs(vision[part]).mean()),
                         mean_absolute_robot=float(np.abs(robot[part]).mean()),mean_absolute_interaction=float(np.abs(joint[part]).mean()))
    save(mul/"attributions.json",dict(ids=d["ids"],contributions=transplants))
    save(mul/"scores.json",dict(groups=all_results,exact_input_controls=d["shared_ticks_commands_language"],
         comparator=meta,heldout_evidence="Recorded physical futures; swapped sensors are diagnostic counterfactuals, without fitting any model."))
    save(mul/"verified.json",dict(protocol=sha(mul/"protocol.json"),predictions=sha(mul/"predictions.json"),scores=sha(mul/"scores.json"),
        grouped_contributions=sha(mul/"attributions.json"),remote_source=sha(mul/"producer.sha256"),physical_conditions=270,models=4,fit_seeds=3))
    for k,v in all_results.items():print(k,{c:x["goals"] for c,x in v["fresh/all"]["outcomes"].items()})


if __name__=="__main__":run(Path(sys.argv[1]))


