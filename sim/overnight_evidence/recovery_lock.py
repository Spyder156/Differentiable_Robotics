"""Calibrate recognition-based and return-based intervention gates on source only; seal all fresh decisions."""
from pathlib import Path
import hashlib,json,os
import numpy as np
from sklearn.linear_model import Ridge
from train import savejson,digest
R=Path(os.getenv("ACQUISITION_ROOT","/workspace/evidence"));S=R/"recovery"
def read(p):return json.loads(p.read_text())
def finish():
    if (S/"decision_lock.json").exists():
        print("Existing frozen decisions",digest(S/"decision_lock.json"),flush=True)
        return
    assert not (S/"branches_test.complete").exists()
    assert not any((S/"branches/test").glob("*.npz")), "Prospective outcomes must remain uncollected before this lock"
    cal=read(S/"cal_reader_scores.json");test=read(S/"test_reader_scores.json");proto=read(S/"protocol.json");assert len(test)==proto["n_test"]
    keys=sorted(cal);X=np.asarray([cal[k]["utility_input"] for k in keys]);Y=[]
    for k in keys:
        with np.load(S/"branches/cal"/(k+"_decision.npz")) as a,np.load(S/"branches/cal"/(k+"_carry.npz")) as b:Y.append(int(a["goal"])-int(b["goal"]))
    Y=np.asarray(Y);mean=X.mean(0);std=X.std(0).clip(.025);reg=Ridge(alpha=12).fit((X-mean)/std,Y)
    u=lambda row:float(reg.predict((np.asarray(row["utility_input"])[None]-mean)/std)[0])
    rules={};policies={}
    for mode in ("causal_all","prefix_all","last_all","prefix_state","prefix_vision"):
        for arm in ("early","decision","late"):
            for rate in ((.25,.50,.75) if arm=="decision" else (.50,)):
                name=f"{mode}_{arm}_b{int(100*rate)}";threshold=float(np.quantile([q[arm][mode][0] for q in cal.values()],rate))
                rules[name]=dict(type="threshold",mode=mode,arm=arm,threshold=threshold,target_rate=rate)
                policies[name]={k:arm if v[arm][mode][0]<threshold else "carry" for k,v in test.items()}
    for mode in ("causal_all","prefix_all","prefix_vision","prefix_state"):
        for channel,label,sgn in ((2,"current_held",1),(3,"observed_loss",-1)):
            name=f"{mode}_{label}_b50";thr=float(np.quantile([sgn*q["decision"][mode][channel] for q in cal.values()],.5))
            rules[name]=dict(type="channel",mode=mode,channel=channel,sign=sgn,threshold=thr)
            policies[name]={k:"decision" if sgn*v["decision"][mode][channel]<thr else "carry" for k,v in test.items()}
    utility={k:u(v) for k,v in test.items()};ut=float(np.quantile([u(v) for v in cal.values()],.5))
    policies["calibrated_return_b50"]={k:"decision" if val>ut else "carry" for k,val in utility.items()}
    policies["positive_calibrated_return"]={k:"decision" if val>0 else "carry" for k,val in utility.items()}
    for mode in ("causal_all","prefix_all","prefix_vision","prefix_state"):
        a=float(np.quantile([q["early"][mode][0] for q in cal.values()],.15));remaining=[q for q in cal.values() if q["early"][mode][0]>=a]
        b=float(np.quantile([q["decision"][mode][0] for q in remaining],min(.99,(.5-.15)/.85)))
        name=mode+"_sequential_b50";rules[name]=dict(type="first_crossing",mode=mode,early=a,decision=b)
        policies[name]={k:"early" if v["early"][mode][0]<a else "decision" if v["decision"][mode][0]<b else "carry" for k,v in test.items()}
    for baseline in ("carry","early","decision","late"):policies["always_"+baseline]={k:baseline for k in test}
    main=policies["prefix_all_decision_b50"]
    # The batch-matched permutation is a comparison, not an implementable per-episode online threshold.
    random={}
    for g in sorted(set(x["group"] for x in test.values())):
        members=sorted((k for k,x in test.items() if x["group"]==g),key=lambda k:hashlib.sha256(("random-control-229/"+k).encode()).hexdigest())
        n=sum(main[k]!="carry" for k in members);random.update({k:"decision" if j<n else "carry" for j,k in enumerate(members)})
    policies["hash_matched_prefix_calls"]=random
    # The sequential controller gets its own exact number of early, later and unused calls per physical task/start.
    sequential=policies["prefix_all_sequential_b50"];matched_times={}
    for g in sorted({x["group"] for x in test.values()}):
        members=sorted((k for k,v in test.items() if v["group"]==g),key=lambda k:hashlib.sha256(("time-control-332/"+k).encode()).hexdigest())
        assigned=sorted(sequential[k] for k in members)
        matched_times.update(zip(members,assigned))
        assert sorted(matched_times[k] for k in members)==sorted(sequential[k] for k in members)
    policies["hash_matched_sequential_times"]=matched_times
    # Diagnostic with privileged disturbance ID, preventing a gate that detects condition alone from receiving credit for fine-grained state reasoning.
    all_rows={z["id"]:z for z in map(json.loads,(S/"manifest.jsonl").read_text().splitlines())}
    by_condition={}
    for mode_name in sorted({all_rows[k]["mode"] for k in keys}):
        hits=[int(Y[j]) for j,k in enumerate(keys) if all_rows[k]["mode"]==mode_name]
        by_condition[mode_name]=(sum(hits)+3*float(np.mean(Y)))/(len(hits)+3)
    privileged={}
    for group in sorted({v["group"] for v in test.values()}):
        ids=[k for k,v in test.items() if v["group"]==group]
        ids.sort(key=lambda k:(-by_condition[all_rows[k]["mode"]],hashlib.sha256(("privileged-prior-72/"+k).encode()).hexdigest()))
        n=sum(main[k]!="carry" for k in ids);privileged.update({k:"decision" if j<n else "carry" for j,k in enumerate(ids)})
    policies["privileged_condition_return_budget"]=privileged
    rules["privileged_condition_return_budget"]=dict(source_smoothed_benefit=by_condition,requires_private_condition_at_test=True)
    training_files={f.name:digest(f) for f in (R/"models").glob("*.pt") if f.stem.rsplit("_s",1)[0] in ("causal_all","prefix_all","last_all","prefix_state","prefix_vision")}
    write=dict(physics=proto["native_branches"],fresh_cases=len(test),rules=rules,choices=policies,
               utility_fit=dict(source_ids=keys,y=Y.tolist(),weights=reg.coef_.tolist(),intercept=float(reg.intercept_),mean=mean.tolist(),scale=std.tolist(),threshold=ut),
               test_return_scores=utility,protocol=digest(S/"protocol.json"),original_recognition_protocol=digest(R/"protocol.json"),models=training_files,
               calibrated_scores=digest(S/"cal_reader_scores.json"),prefix_scores=digest(S/"test_reader_scores.json"))
    savejson(S/"decision_lock.json",write);print("LOCK",len(test),len(policies),sum(v!="carry" for v in main.values()),digest(S/"decision_lock.json"),flush=True)
if __name__=="__main__":finish()
