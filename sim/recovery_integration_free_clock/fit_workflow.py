"""Wait for native source trees, seal source-only weights, and score the fresh trial in order."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"recovery_integration_model"))
from drive import LOCAL,WORK,grab,json_file,put,remote,wait_for
from prepare import digest


ROOT=LOCAL.parent/"phase_grid"
FIT=ROOT/"fit"
REMOTE_ROOT=WORK+"/phase_grid"
TICKS=(15,35,55,75,95)
BRANCHES=("carry",)+tuple(f"tick_{t}"for t in TICKS)


def pack(split,rows):
    paths=[ROOT/split/"features"/(r["id"]+".npz")for r in rows];wait_for(paths)
    values={};origin={};ids=[]
    for row,path in zip(rows,paths):
        uid=row["id"];origin[uid]=digest(path)
        with np.load(path)as f:
            assert str(f["id"])==uid
            for key,shape in (("emission",(5,9,192)),("queue",(5,9,20,9)),("age",(5,9)),("available",(5,)),("language",(512,)),("times",(5,))):
                value=f[key];assert value.shape==shape and np.isfinite(value).all(),(uid,key,value.shape)
                values.setdefault(key,[]).append(value)
            av=f["available"].astype(bool)
            assert (np.asarray(TICKS)[av]==f["times"][av]).all() and np.all(f["age"][av,-1]==5)
            assert not np.any(np.diff(av.astype(int))>0)
            ids.append(uid)
    target=FIT/(split+"_features.npz");np.savez_compressed(target,ids=ids,**{k:np.stack(v)for k,v in values.items()})
    json_file(FIT/(split+"_sensor_hashes.json"),origin)
    put(target,"phase_grid/"+target.name)
    return {i:m.tolist()for i,m in zip(ids,values["available"])}


def native(split,rows):
    paths=[ROOT/split/k/(r["id"]+".npz")for r in rows for k in BRANCHES];wait_for(paths)
    returns={};counts={};audits={}
    for row in rows:
        uid=row["id"];returns[uid]={};counts[uid]={};audits[uid]={}
        for branch in BRANCHES:
            p=ROOT/split/branch/(uid+".npz")
            with np.load(p)as d:
                assert str(d["id"])==uid and d["success"] in (0,1)
                goal=int(d["success"]);steps=int(d["steps"]);calls=int(len(d["launch"]));fork=int(d["fork"])
                assert fork<0 or (branch!="carry" and fork==int(branch[5:]))
                assert calls==(steps+9)//10+int(fork>=0)
                audited=json.loads(str(d["prefix_error"]));initial=bool(d["initial_match"])
                assert initial and all(audited[k]==0 for k in ("q","a","front","physics")),(uid,branch,audited)
                returns[uid][branch]=goal
                counts[uid][branch]=dict(elective=int(fork>=0),plans=calls,steps=steps)
                audits[uid][branch]=dict(sha256=digest(p),initial=initial,prefix_error=audited,actual_fork=fork)
    json_file(FIT/(split+"_native_receipts.json"),audits)
    return returns,counts


def results(rows):
    lock=json.loads((FIT/"decision_lock.json").read_text())
    assert digest(FIT/"test_decisions.json")==lock["decisions_sha256"]
    ds=json.loads((FIT/"test_decisions.json").read_text())["rows"];assert [r["id"]for r in rows]==[r["id"]for r in ds]
    pay,count=native("test",rows);case_table=[]
    for r,d in zip(rows,ds):
        uid=r["id"];opts={k for k,v in pay[uid].items()if v==max(pay[uid].values())}
        methods={k:spec["choice"]for k,spec in d["methods"].items()}
        for k in ("signed","direct"):
            for ix,seed in enumerate((11,22,33)):methods[f"{k}_{seed}"]=d["methods"][k]["per_seed_choices"][ix]
        methods.update({k:k for k in BRANCHES});methods["hindsight"]=next(k for k in BRANCHES if k in opts)
        case_table.append(dict(id=uid,task=r["task_name"],unseen=bool(r["meta"]["heldout"]),condition=r["mode"],payoffs=pay[uid],
            selected={name:dict(choice=k,success=pay[uid][k],**count[uid][k])for name,k in methods.items()}))
    report={}
    for part,cells in (("all",case_table),("source_instructions",[c for c in case_table if not c["unseen"]]),
            ("excluded_instructions",[c for c in case_table if c["unseen"]]),*[(m,[c for c in case_table if c["condition"]==m])for m in ("nominal","offset_far")]):
        tasks=sorted({c["task"]for c in cells});rng=np.random.default_rng(20261229)
        draws=rng.integers(0,len(tasks),(20000,len(tasks)))
        panel={}
        for name in cells[0]["selected"]:
            scores=np.array([c["selected"][name]["success"]for c in cells])
            comparison={}
            for ref in ("direct","carry","source_constant"):
                dif=scores-np.array([c["selected"][ref]["success"]for c in cells])
                taskmeans=np.array([np.mean([v for c,v in zip(cells,dif)if c["task"]==t])for t in tasks])
                comparison[ref]=dict(wins=int((dif>0).sum()),losses=int((dif<0).sum()),ties=int((dif==0).sum()),
                      difference=float(dif.mean()),task_cluster_ci95=np.quantile(taskmeans[draws].mean(1),[.025,.975]).tolist())
            hist={k:sum(c["selected"][name]["choice"]==k for c in cells)for k in BRANCHES}
            panel[name]=dict(completed=int(scores.sum()),starts=len(cells),instructions=len(tasks),timing=hist,
              elective=sum(c["selected"][name]["elective"]for c in cells),plans=sum(c["selected"][name]["plans"]for c in cells),
              paired=comparison)
        report[part]=panel
    json_file(FIT/"scores.json",dict(decision_lock=digest(FIT/"decision_lock.json"),test_pair_hash=digest(FIT/"test_native_receipts.json"),
              protocol=digest(FIT/"fit_protocol.json"),statistics=report,cases=case_table))


def run():
    import shutil
    FIT.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(HERE/"fit_protocol.json",FIT/"fit_protocol.json")
    shutil.copyfile(HERE/"fitter.py",FIT/"fitter.py")
    wait_for([ROOT/"protocol.json"])
    spec=json.loads((ROOT/"protocol.json").read_text());assert list(TICKS)==spec["grid"]
    source=[r for r in spec["rows"]if r["split"]=="source"];test=[r for r in spec["rows"]if r["split"]=="test"]
    assert len(source)==12 and len(test)==18
    remote(f"mkdir -p {REMOTE_ROOT}")
    put(HERE/"fitter.py","phase_grid/fitter.py")
    # Copy the exact gate implementation sealed for the original two-opportunity study.
    gate_source=LOCAL/"gates/gate.py";original=json.loads((LOCAL/"gates/weights_lock.json").read_text())
    assert digest(gate_source)==original["code"]["gate.py"]
    put(gate_source,"phase_grid/gate.py")
    if not (FIT/"weights_lock.json").exists():
        pack("source",source);src,_=native("source",source)
        json_file(FIT/"source_rewards.json",src);put(FIT/"source_rewards.json","phase_grid/source_rewards.json")
        remote(f"cd {REMOTE_ROOT} && OMP_NUM_THREADS=2 nice -n 6 python -Bu fitter.py {REMOTE_ROOT} fit")
        weight=grab("phase_grid/gates.pt",FIT/"gates.pt");audit=grab("phase_grid/training_audit.json",FIT/"training_audit.json")
        json_file(FIT/"weights_lock.json",dict(weights_sha256=weight,audit_sha256=audit,gate_sha256=digest(gate_source),
                 fitter=digest(HERE/"fitter.py"),source_reward_sha256=digest(FIT/"source_rewards.json"),source_features=digest(FIT/"source_features.npz"),
                 protocol=digest(ROOT/"protocol.json"),fit_protocol=digest(FIT/"fit_protocol.json"),source_cases=12))
        print("Source weights locked",weight,flush=True)
    if not (FIT/"decision_lock.json").exists():
        pack("test",test)
        remote(f"cd {REMOTE_ROOT} && OMP_NUM_THREADS=2 python -B fitter.py {REMOTE_ROOT} predict")
        d=grab("phase_grid/test_decisions.json",FIT/"test_decisions.json")
        json_file(FIT/"decision_lock.json",dict(decisions_sha256=d,weights_lock_sha256=digest(FIT/"weights_lock.json"),
                 test_features_sha256=digest(FIT/"test_features.npz"),cases=18,used_test_rewards=False))
        print("Target choices locked",d,flush=True)
    results(test)
    print("All native rewards scored",digest(FIT/"scores.json"),flush=True)


if __name__=="__main__":run()
