"""Fixed source qualification and training-exposure controls for the native panel."""
import argparse
import json
from pathlib import Path


def frozen(params):
    q=[]
    for suite in ("spatial","object","goal"):
        for t in (0,4):
            q.append(dict(id=f"{suite}_t{t:02d}_i07_nominal",suite=suite,task=t,init=7,dy=0.,
                          disturbance="nominal",donor=None,exposure="source_validation_layout"))
    return dict(qualification_cases=q,qualification_checkpoints=[600,2400,9600],qualification_seeds=[11,22,33],
                qualification_policies=["conventional","fixed","direct","turn"],
                primary_maturity=9600,early_learning_checkpoints=[600,2400],early_seeds=[11],
                early_schedules=["live"],early_cases=[r["id"] for r in params["final"]["cases"]],
                requirements="The four matched source receipts, same initial state and gradient window order, must be present before any held-out run from that fit family. Exposures and panel sizes are fixed in advance. No target threshold, model, roster or retraining decision depends on the held native returns. Source validation qualification is an independently labeled measurement of input parity, cadence and endpoint competence. Uncapped fixed and adaptive free-running outputs are preserved from every deployed model.")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("registry",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();text=json.dumps(frozen(json.loads(a.registry.read_text())),indent=2)+"\n"
    if a.output.exists():assert a.output.read_text()==text
    a.output.write_text(text)
