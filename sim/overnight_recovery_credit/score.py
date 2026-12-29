"""Select measured physical branches with sealed predictions and report matched utility."""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

from prepare import save,sha


def table(values, base, selected, groups):
    group_set={g for g in groups}
    means=np.array([np.mean((values-base)[np.asarray(groups)==g]) for g in sorted(group_set)])
    ci=np.quantile(np.random.default_rng(221).choice(means,(10000,len(means))).mean(1),[.025,.975])
    return dict(n=len(values),goals=int(values.sum()),comparison_goals=int(base.sum()),calls=int(selected.sum()),
                gains=int((values>base).sum()),losses=int((values<base).sum()),task_delta=float(means.mean()),task_interval=ci.tolist())


def run(root):
    rows=json.loads((root/"rows.json").read_text())
    assert (root/"fit.complete").is_file() and len(rows)==240
    goals=json.loads((root/"goals.json").read_text())
    signed=json.loads((root/"inputs.json").read_text())
    assert all(sha(root/f)==h for f,h in signed.items())
    ids=[r["id"] for r in rows];cal=[r for r in rows if r["id"].startswith("cal/")]
    assert set(r["initial"] for r in cal).isdisjoint(r["initial"] for r in rows[60:])
    assert set(r["instruction"] for r in cal).isdisjoint(r["instruction"] for r in rows[60:] if r["heldout"])
    actual=np.array([[goals[i][v] for v in ("carry","decision")] for i in ids])
    testrows=rows[60:]; t=np.arange(180)
    outcomes={}; predictions={}; choice={}; rates={}; paired={}
    receipts={}
    for kind in ("turn","direct"):
        for fit in ("frozen","adapted"):
            label=f"{kind}/{fit}"
            seeds=[]
            for s in (11,22,33):
                p=root/"fits"/f"{kind}_{fit}_{s}.json";d=json.loads(p.read_text())
                assert d["ids"]==ids and d["protocol"]==sha(root/"protocol.json")
                assert sha(p.with_suffix(".pt"))==d["checkpoint"]
                assert receipts.setdefault(s,d["schedule"])==d["schedule"]
                seeds.append(d["prediction"])
            scores=np.mean(seeds,axis=0)
            predictions[label]=scores.tolist()
            for thresh,val in (("positive",0.),("median",np.median(scores[:60]))):
                name=label+"/"+thresh;sel=scores[60:]>val
                choice[name]=sel;outcomes[name]=actual[t+60,sel.astype(int)]
    for k,sel in (("carry",np.zeros(180,bool)),("retry",np.ones(180,bool))):
        choice[k]=sel;outcomes[k]=actual[t+60,sel.astype(int)]
    groups=np.array([r["task"] for r in testrows]); conditions=np.array([r["mode"] for r in testrows])
    scopes={"all":np.ones(180,bool),"familiar":np.array([not r["heldout"] for r in testrows]),"heldout":np.array([r["heldout"] for r in testrows])}
    for scope,mask in scopes.items():
        rates[scope]={};paired[scope]={}
        for k,sel in choice.items():
            panel=table(outcomes[k][mask],outcomes["carry"][mask],sel[mask],groups[mask])
            expected=0.
            for g in set(groups[mask]):
                for cond in set(conditions[mask]):
                    cell=(groups==g)&(conditions==cond)&mask
                    assert cell.sum()==4
                    nsel=sel[cell].mean()
                    expected+=(outcomes["carry"][cell]*(1-nsel)+outcomes["retry"][cell]*nsel).sum()
            rates[scope][k]=dict(**panel,blind_matched_expected=float(expected))
        for fit in ("adapted","frozen"):
            for cutoff in ("positive","median"):
                key=f"{fit}/{cutoff}";a="turn/"+key;b="direct/"+key
                paired[scope][key]=table(outcomes[a][mask],outcomes[b][mask],choice[a][mask],groups[mask])
    save(root/"gates.json",{k:v.astype(int).tolist() for k,v in choice.items()})
    save(root/"predictions.json",predictions)
    score=dict(train_conditions=60,test_conditions=180,training_instructions=6,test_instructions=9,calibration_decisive=int((actual[:60,0]!=actual[:60,1]).sum()),
               informative_test_conditions=int((actual[60:,0]!=actual[60:,1]).sum()),oracle=int(actual[60:].max(1).sum()),
               rates=rates,geometric_minus_direct=paired,protocol=sha(root/"protocol.json"),source_hashes=sha(root/"source_digests.json"),
               scope="No new trajectories. The goal for each prediction is the outcome of the actual branch executed from the identical measured prefix.")
    save(root/"scores.json",score)
    hashes={p.name:sha(p) for p in (root/"fits").glob("*.json")}
    assert len(hashes)==12
    save(root/"verified.json",dict(scores=sha(root/"scores.json"),fits=hashes,physical_input_files=720,calibrated_native_pairs=60,test_native_pairs=180,
                                 producer_manifest=sha(root/"producer.sha256"),gates=sha(root/"gates.json"),predictions=sha(root/"predictions.json")))
    print({k:(v["goals"],v["calls"]) for k,v in rates["all"].items()})


if __name__=="__main__":
    run(Path(sys.argv[1]))

