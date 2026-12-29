"""Independent reconstruction of the locked third-layout predictions and physical outcomes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, record):
    tmp=path.with_suffix(".part")
    tmp.write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def film(z, key, name, root):
    ticks=z["frames"].astype(int)
    out={"ticks":ticks.tolist(),"steps":len(z["actions"]),"goal":bool(z["goal"])}
    for sensor in ("rgb","wrist"):
        pixels=z[sensor]
        h,w=pixels.shape[1:3]
        sheet=Image.new("RGB",(8*w,((len(ticks)+7)//8)*h))
        for i,p in enumerate(pixels):sheet.paste(Image.fromarray(p),(i%8*w,i//8*h))
        filename=f"{key}_{name}_{sensor}.webp"
        sheet.save(root/filename,quality=82,method=3)
        out.update(h=h,w=w)
        out[sensor]="frames/"+filename
    return out


def contrast(out, ref, tasks):
    delta=out.astype(int)-ref.astype(int)
    groups=[delta[tasks==k] for k in np.unique(tasks)]
    rng=np.random.default_rng(2912273)
    draws=rng.integers(len(groups),size=(20000,len(groups)))
    sums=np.array([v.sum() for v in groups])
    sizes=np.array([len(v) for v in groups])
    ci=100*np.quantile(sums[draws].sum(1)/sizes[draws].sum(1),[.025,.975])
    return dict(n=len(delta),tasks=len(groups),a=int(out.sum()),b=int(ref.sum()),
                wins=int((delta>0).sum()),losses=int((delta<0).sum()),
                pp=float(100*delta.mean()),task_interval_pp=ci.tolist())


def tally(rows, actor_choices, primary, direct):
    tasks=np.array([r["task_name"] for r in rows]);held=np.array([r["heldout"] for r in rows])
    starts=np.array([[r["carry"],r["retry"]] for r in rows],bool)
    indices=np.arange(len(rows))
    choices={model:np.array([actor_choices[r["id"]][model] for r in rows],bool)
             for model in actor_choices[rows[0]["id"]]}
    choices.update(carry=np.zeros(len(rows),bool),retry=np.ones(len(rows),bool))
    chosen={m:starts[indices,c.astype(int)] for m,c in choices.items()}
    groups={}
    for tag,mask in (("all",np.ones(len(rows),bool)),("represented",~held),("heldout",held)):
        if not mask.any():continue
        goals={m:dict(goals=int(v[mask].sum()),n=int(mask.sum()),retry_calls=int(choices[m][mask].sum()),
                      vs_carry=contrast(v[mask],chosen["carry"][mask],tasks[mask])) for m,v in chosen.items()}
        groups[tag]=dict(models=goals,primary_vs_comparator=contrast(chosen[primary][mask],chosen[direct][mask],tasks[mask]),
                         decisive=int(np.sum(mask & (starts[:,0]!=starts[:,1]))),
                         oracle=int(starts[mask].any(axis=1).sum()))
    return groups


def equal_budget(rows, utilities, primary, comparator, precontact=False):
    key_for=lambda r:(r["task_name"],r["init"]) if precontact else r["task_name"]
    tasks=sorted({key_for(r) for r in rows})
    per_group, budget = (3,1) if precontact else (5,2)
    models=sorted(utilities[rows[0]["id"]])
    chosen={m:{} for m in models}
    oracle=0
    expected=0.
    for task in tasks:
        group=[r for r in rows if key_for(r)==task]
        assert len(group)==len({r["mode"] for r in group})==per_group
        gains=[int(r["retry"])-int(r["carry"]) for r in group]
        base=sum(r["carry"] for r in group)
        oracle+=base+sum(sorted(gains,reverse=True)[:budget])
        expected+=base+budget/per_group*sum(gains)
        for model in models:
            ordered=sorted(group,key=lambda r:(-utilities[r["id"]][model],hashlib.sha256(r["id"].encode()).hexdigest()))
            selected={r["id"] for r in ordered[:budget]}
            for r in group:
                chosen[model][r["id"]]=r["retry"] if r["id"] in selected else r["carry"]
    task_ids=np.array([r["task_name"] for r in rows])
    scores={m:np.array([chosen[m][r["id"]] for r in rows]) for m in models}
    return dict(expected_uniform=float(expected),oracle=int(oracle),calls=budget*len(tasks),
                goals={m:int(a.sum()) for m,a in scores.items()},
                primary_vs_comparator=contrast(scores[primary],scores[comparator],task_ids))


def inspect_native(root, cases, choices, utilities, primary, direct, lock_file, *, precontact=False, source=None):
    # Caller must authenticate the decision file recorded by the independent model owner first.
    assert lock_file.is_file() and set(choices)=={c["id"] for c in cases}
    source=root if source is None else source
    viewer=root/"reader"
    media=viewer/"frames"
    media.mkdir(exist_ok=True,parents=True)
    rows=[];digests={}
    for c in cases:
        key=c["id"]
        paths=[source/"prefix"/(key+".npz"),source/"branches"/(key+"_carry.npz"),source/"branches"/(key+"_decision.npz")]
        for p in paths:digests[str(p.relative_to(root))]=sha(p)
        with np.load(paths[0]) as pre,np.load(paths[1]) as carry,np.load(paths[2]) as retry:
            t=int(pre["decision"])
            assert str(pre["id"])==str(carry["id"])==str(retry["id"])==key
            receipt=read(source/"receipts"/(key+"_prefix.json"))
            assert receipt["sensor_sha"]==sha(paths[0])
            assert receipt["initial"]==str(carry["initial"])==str(retry["initial"])
            if "initial" in pre.files:assert receipt["initial"]==str(pre["initial"])
            ticks=pre["ticks"].astype(int)
            assert np.array_equal(pre["q"],carry["q"][ticks])
            for i,control in enumerate(ticks):
                if control>0:assert np.array_equal(pre["prev"][i],carry["actions"][control-1])
            prefix=receipt["prefix_hash"][str(t)]
            assert all(json.loads(str(v["prefix_hash"]))[str(t)]==prefix for v in (carry,retry))
            assert min(len(carry["actions"]),len(retry["actions"]))>=t
            for field,n in (("actions",t),("q",t+1),("truth_positions",t+1),("truth_touch",t+1),("truth_grasp",t+1),("truth_clauses",t+1)):
                assert np.array_equal(carry[field][:n],retry[field][:n]),(key,field)
            ca=carry["frames"]<=t;cb=retry["frames"]<=t
            for field in ("frames","rgb","wrist"):
                assert np.array_equal(carry[field][ca],retry[field][cb]),(key,field)
            movies=[film(v,key,name,media) for v,name in ((carry,"carry"),(retry,"retry"))]
            rows.append({**c,"instruction":str(pre["instruction"]),"decision":t,"carry":bool(carry["goal"]),
                         "retry":bool(retry["goal"]),"movies":movies,"choices":choices[key]})
    result=dict(cases=len(cases),branch_episodes=2*len(cases),matched_applied_prefix_controls=sum(r["decision"] for r in rows),
        native_applied_controls=sum(m["steps"] for r in rows for m in r["movies"]),
        study="precontact" if precontact else "postlift",predictions_lock=sha(lock_file),primary=primary,direct=direct,groups=tally(rows,choices,primary,direct),
        equal_budget=equal_budget(rows,utilities,primary,direct,precontact))
    save(root/"verified_native_digests.json",digests)
    save(root/"independent_scores.json",result)
    data=dict(rows=rows,result=result)
    template=Path(__file__).with_name("third_recovery_view.html").read_text()
    (viewer/"index.html").write_text(template.replace("/*DATA*/null",json.dumps(data,separators=(",",":")).replace("</","<\\/")))
    return result



def main(study):
    root=study/"encoder_ablation/recovery_third"
    model=study/"encoder_ablation/sensor_readout/third"
    lock_file=model/"decision_lock.json"
    choices_file=model/"decisions.json"
    lock=read(lock_file)
    assert lock["decisions_sha256"]==sha(choices_file)
    assert lock["weight_lock_sha256"]==sha(model/"weight_lock.json") and not lock["new_native_goals_received"]
    assert lock["roster"]==sha(root/"cases.jsonl") and lock["primary"]==["angle_true","direct_true"]
    assert lock["n"]==45 and lock["fit_support"]==60
    outputs=read(choices_file)["rows"]
    cases=[json.loads(line) for line in (root/"cases.jsonl").read_text().splitlines()]
    assert len(outputs)==len(cases)==45
    prefix=read(root/"prefix_verified.json")
    assert len(prefix["exposed_sha256"])==45
    for name,digest in prefix["exposed_sha256"].items():assert sha(root/"exposed"/name)==digest
    choices={v["id"]:v["choices"] for v in outputs}
    utilities={v["id"]:v["utilities"] for v in outputs}
    assert len(choices)==len(utilities)==45
    required={"angle_intact","angle_true","angle_exchanged","direct_true","wrist","fingers"}
    for case in cases:
        key=case["id"]
        assert required<=set(choices[key]) and set(choices[key])==set(utilities[key])
        for name,bit in choices[key].items():
            assert type(bit) in (bool,int) and bit in (0,1) and np.isfinite(utilities[key][name])
            assert bit==(utilities[key][name]>0),(key,name)
    result=inspect_native(root,cases,choices,utilities,"angle_true","direct_true",lock_file)
    print(json.dumps(result["groups"]["all"]["primary_vs_comparator"],indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("study",type=Path)
    main(parser.parse_args().study)

