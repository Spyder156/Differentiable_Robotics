"""Check all applied commands, paired sensors and fits before scoring the chart experiment."""
import json
import sys
from pathlib import Path
import numpy as np

from design import ARMS,SEEDS,atomic,register,sha
from measure import one,paired,rates
from prefixes import compare


def run(root):
    design=register(root);pairs={};rows=[];fits={}
    for arm in ARMS:
        base=root/arm
        assert sha(base/"chart.pt")==json.loads((base/"export.json").read_text())["chart"]
        for seed in SEEDS:
            tag=f"{arm}_{seed}";lock=base/"locks"/(tag+".json");weight=base/"models"/(tag+".pt")
            cert=json.loads(lock.read_text());wh=sha(weight);lh=sha(lock)
            assert wh==cert["checkpoint"] and cert["protocol"]==sha(root/"motor_protocol.json")
            fits[tag]=json.loads(weight.with_suffix(".json").read_text())
            for c in design["cases"]:
                key=c["suite"],c["task"],c["init"],seed
                p=base/"native"/f"{c['suite']}_t{c['task']:02}_i{c['init']:02}_{tag}.npz"
                r=one(p);assert r["kind"]==arm and r["weight"]==wh and r["lock"]==lh
                rows.append(r);pairs.setdefault(key,{})[arm]=p
    assert len(rows)==480 and len(pairs)==240
    audits=[]
    for key,paths in sorted(pairs.items()):
        obs={}
        for a,p in paths.items():
            with np.load(p) as f:obs[a]={k:f[k] for k in ("start","a","q","img")}
        audits.append(dict(key=key,**compare(obs["wide"],obs["bounded"])))
    for seed in SEEDS:
        left,right=(fits[f"{a}_{seed}"] for a in ARMS)
        assert all(left[k]==right[k] for k in ("initial_parameters","full_training_schedule","source_labels","params"))
    results={}
    for split in ("all","familiar","unseen","spatial","object","goal","10"):
        rr=[r for r in rows if split=="all" or split in (r["suite"],r["exposure"])]
        results[split]=dict(rates={a:rates([r for r in rr if r["kind"]==a]) for a in ARMS},
            contrasts={g:paired(rr,"wide","bounded",g,g!="success") for g in ("success","lift","grasp","contact")})
    bad=[x for x in audits if not(x["start_equal"] and x["shared_prefix_q_equal"] and x["shared_prefix_front_equal"])]
    atomic(root/"rows.json",rows);atomic(root/"prefixes.json",audits)
    atomic(root/"chart_scores.json",dict(complete=True,physical_trials=len(rows),paired=len(audits),mismatches=bad,
        groups=results,protocol=sha(root/"motor_protocol.json"),calibration=sha(root/"calibration.json")))
    (root/"scored.complete").write_text("480 simulations, 240 matched pairs.\n")


if __name__=="__main__":run(Path(sys.argv[1]))
