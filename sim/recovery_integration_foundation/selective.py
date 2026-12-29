"""Fit the same selective reference-retry comparator for the released policy."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"recovery_integration_eval"))
from proprio_gate import REG, fit, observed, predict
from score import paired

ARMS=["carry10","early_retry10","late_retry10"]

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def freeze(path,record):
    if path.exists():
        assert json.loads(path.read_text())==record
    else:
        path.write_text(json.dumps(record,indent=2)+"\n")

def register(root):
    parent=root/"native/protocol.json"
    cases=[r for r in json.loads(parent.read_text())["rows"] if r["split"]=="source"]
    assert len(cases)==60
    out=root/"foundation_source"
    out.mkdir(exist_ok=True)
    freeze(out/"protocol.json",dict(cases=cases,arms=ARMS,parent=sha(parent),test=sha(root/"foundation/protocol.json"),
        sensors=sha(Path(observed.__code__.co_filename)),
        plan="Give pi0.5 its own 60 source starts (layouts 28 and 31) and three actual futures each. Compare ordinary, source-best constant timing, 12-input proprio timing calibrated for pi0.5 and transfer of the equivalent ACT readout. Both actors receive the same reference recovery implementation. Select ridge by leave-layout-out source goals, ties prefer larger ridge. Constant ties prefer carry then early. Freeze per-case test choices before scoring test goals.",
        outcomes="Compare full-goal completion, interventions, paired wins and losses on all ninety matched starts. Report ordinary and disturbed panels."))

def inputs(folder,rows):
    x=np.zeros((len(rows),2,12));av=np.zeros((len(rows),2),bool);hashes={}
    for i,r in enumerate(rows):
        with np.load(folder/"results"/(r["id"]+"_carry10.npz")) as z:
            q=z["q"];a=z["a"];times=[int(z[k]) for k in ("early","late")]
        prev=np.vstack([np.zeros((1,7),"f"),a])
        assert len(q)==len(prev)
        for j,t in enumerate(times):
            av[i,j]=0<=t<len(a)
            if av[i,j]:
                ix=np.maximum(0,np.arange(t-19,t+1));x[i,j]=observed(q[ix],prev[ix])
        hashes[r["id"]]=hashlib.sha256(x[i].tobytes()+av[i].tobytes()).hexdigest()
    return x,av,hashes

def returns(folder,rows):
    y=np.zeros((len(rows),3),int)
    for i,r in enumerate(rows):
        for j,arm in enumerate(ARMS):
            with np.load(folder/"results"/(r["id"]+"_"+arm+".npz")) as z:
                y[i,j]=int(z["success"])
    return y

def seal(root):
    src=root/"foundation_source";target=root/"foundation"
    protocol=json.loads((src/"protocol.json").read_text())
    assert protocol["sensors"]==sha(Path(observed.__code__.co_filename))
    cases=protocol["cases"]
    x,av,hashes=inputs(src,cases);y=returns(src,cases)
    layout=np.array([r["init"] for r in cases]);folds={}
    for lam in REG:
        folds[str(lam)]=[]
        for val in sorted(set(layout)):
            tr=layout!=val;m=fit(x[tr],av[tr],y[tr],lam)
            choices=predict(m,x[~tr],av[~tr])[0]
            folds[str(lam)].append(int(y[~tr][np.arange(len(choices)),choices].sum()))
    lam=max(REG,key=lambda k:(sum(folds[str(k)]),k))
    m=fit(x,av,y,lam);constant=int(np.argmax(y.sum(0)))
    weights=src/"weights.json"
    freeze(weights,dict(inputs=hashes,protocol=sha(src/"protocol.json"),returns=y.tolist(),folds=folds,ridge=lam,model=m,constant=ARMS[constant]))
    other=root/"analysis/proprio/weights.json"
    transferred=json.loads(other.read_text())["models"]["reference_retry"]["model"]
    cases=json.loads((target/"protocol.json").read_text())["cases"];x,av,h=inputs(target,cases)
    policies=dict(pi_calibrated=predict(m,x,av)[0],act_transferred=predict(transferred,x,av)[0],
                  pi_source_constant=np.where(av[:,constant-1],constant,0) if constant else np.zeros(len(x),int))
    choices={r["id"]:{name:ARMS[v[i]] for name,v in policies.items()} for i,r in enumerate(cases)}
    freeze(src/"decision_lock.json",dict(choices=choices,inputs=h,weights=sha(weights),transfer=sha(other)))
    print("Sealed",len(choices),lam,ARMS[constant])

def score(root):
    src=root/"foundation_source";lock=json.loads((src/"decision_lock.json").read_text())
    assert lock["weights"]==sha(src/"weights.json")
    main=json.loads((root/"foundation/summary.json").read_text())
    act=json.loads((root/"analysis/proprio/decisions.json").read_text())["rows"]
    rows=[]
    for r in main["rows"]:
        rid=r["id"];selected=lock["choices"][rid];goals=dict(r["goals"])
        goals.update({k:goals[arm] for k,arm in selected.items()})
        goals["act_calibrated"]=goals["act_"+act[rid]["reference_retry"]["choice"]]
        rows.append(dict(id=rid,task=r["task"],mode=r["mode"],goals=goals,choices=selected))
    panels={}
    for k,group in (("all",rows),("nominal",[r for r in rows if r["mode"]=="nominal"]),("disturbed",[r for r in rows if r["mode"]!="nominal"])):
        panels[k]=dict(n=len(group),goals={a:sum(r["goals"][a] for r in group) for a in group[0]["goals"]},
            interventions={a:sum(r["choices"][a]!="carry10" for r in group) for a in group[0]["choices"]},
            comparisons=[paired(group,"pi_calibrated",a) for a in ("carry10","early_retry10","pi_source_constant","act_calibrated","act_transferred")])
    (src/"summary.json").write_text(json.dumps(dict(panels=panels,rows=rows,decision_lock=sha(src/"decision_lock.json")),indent=2)+"\n")
    print(panels["all"]["goals"])

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("action",choices=["register","seal","score"])
    args=p.parse_args();globals()[args.action](args.root)
