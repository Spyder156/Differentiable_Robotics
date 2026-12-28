"""Validate each weighted native trajectory and score matched physical interventions."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from design import ARMS,SEEDS,atomic,register,sha
from measure import one,paired,rates
from prefixes import compare


def run(root,partial=False):
    plan=register(root);rows=[];lookup=defaultdict(dict);records={}
    for arm in ARMS:
        base=root/arm
        for seed in SEEDS:
            tag=f"{arm}_{seed}";receipt=base/"models"/(tag+".json");lock=base/"locks"/(tag+".json")
            if not lock.exists():
                if not partial:raise FileNotFoundError(lock)
                continue
            fit=json.loads(receipt.read_text());wh=sha(base/"models"/(tag+".pt"));lh=sha(lock)
            cert=json.loads(lock.read_text());assert wh==fit["weights"]==cert["checkpoint"] and cert["protocol"]==sha(root/"motor_protocol.json")
            records[arm,seed]=fit
            for c in plan["cases"]:
                p=base/"native"/f"{c['suite']}_t{c['task']:02d}_i{c['init']:02d}_{tag}.npz"
                if not p.exists():
                    if not partial:raise FileNotFoundError(p)
                    continue
                r=one(p);assert r["kind"]==arm and r["seed"]==seed and r["lock"]==lh and r["weight"]==wh
                lookup[(c["suite"],c["task"],c["init"],seed)][arm]=p;rows.append(r)
    audits=[]
    for (suite,task,init,seed),v in lookup.items():
        if len(v)==2:
            def data(path):
                with np.load(path)as f:return {k:f[k]for k in ("start","q","a","img")}
            audits.append(dict(suite=suite,task=task,init=init,seed=seed,**compare(data(v["static"]),data(v["ordered"]))))
    for seed in SEEDS:
        if all((x,seed)in records for x in ARMS):
            a,b=(records[x,seed]for x in ARMS)
            assert all(a[k]==b[k]for k in ("initial_parameters","full_training_schedule","params","source_labels","protocol"))
    wrong=[r for r in audits if not(r["start_equal"]and r["shared_prefix_q_equal"]and r["shared_prefix_front_equal"])]
    flagged={(r["suite"],r["task"],r["init"],r["seed"])for r in wrong}
    groups={}
    for name in ("all","familiar","unseen","spatial","goal","object","10"):
        sub=[r for r in rows if name=="all"or name in (r["suite"],r["exposure"])]
        exact=[r for r in sub if (r["suite"],r["task"],r["init"],r["seed"])not in flagged]
        groups[name]=dict(rates={arm:rates([r for r in sub if r["kind"]==arm])for arm in ARMS},contrasts={key:dict(all=paired(sub,"static","ordered",key,key!="success"),strict=paired(exact,"static","ordered",key,key!="success"))for key in ("success","lift","grasp","contact")})
    expected=2*len(SEEDS)*len(plan["cases"]);result=dict(expected=expected,observed=len(rows),complete=len(rows)==expected,groups=groups,prefix_pairs=len(audits),prefix_mismatches=wrong,predeployment=sha(root/"motor_protocol.json"))
    atomic(root/"motor_rows.json",rows);atomic(root/"motor_prefixes.json",audits);atomic(root/"motor_scores.json",result)
    if not partial:
        assert len(rows)==480 and len(audits)==240
        (root/"motor.complete").write_text("480 native trajectories verified\n")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("--partial",action="store_true");a=p.parse_args();run(a.root,a.partial)
