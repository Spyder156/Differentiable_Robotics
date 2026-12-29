"""Separate calls on already-held targets from calls on empty hands, using hidden state only for scoring."""
import json
from collections import defaultdict

import numpy as np


def score(root):
    ids=json.loads((root/"intent/protocol.json").read_text())["target"]
    records=[]
    for rid in ids:
        with np.load(root/"test/sealed"/(rid+"_carry.npz")) as baseline:
            carry=int(baseline["success"])
        alternatives={}
        for stage in ("early","late"):
            with np.load(root/"intent/test"/(stage+"_active")/(rid+".npz")) as forced:
                alternatives[stage]=int(forced["success"])
        for policy in ("signed","direct"):
            with np.load(root/"intent/test"/policy/(rid+".npz")) as rollout:
                events=json.loads(str(rollout["opportunities"]))
                target=int(rollout["truth_target"])
                for event in events:
                    t=event["tick"];stage=event["stage"]
                    hold=bool(rollout["truth_grasp"][t,target])
                    # No late event is included if the robot invoked its option early.
                    records.append(dict(id=rid,policy=policy,stage=stage,tick=t,bilateral_before_choice=hold,
                                        elected=bool(event["trigger"]),utility=event["utility"],
                                        carry_outcome=carry,forced_outcome=alternatives[stage],
                                        native_outcome=int(rollout["success"])))
    groups=defaultdict(list)
    for row in records:
        key=f"{row['policy']}/{row['stage']}/{'held' if row['bilateral_before_choice'] else 'empty'}"
        groups[key].append(row)
    summary={}
    for key,rows in groups.items():
        elected=[r for r in rows if r["elected"]]
        summary[key]=dict(reached=len(rows),elected=len(elected),improved=sum(r["forced_outcome"]>r["carry_outcome"] for r in elected),
                          worsened=sum(r["forced_outcome"]<r["carry_outcome"] for r in elected),
                          feasible_gains=sum(r["forced_outcome"]>r["carry_outcome"] for r in rows),
                          feasible_losses=sum(r["forced_outcome"]<r["carry_outcome"] for r in rows),
                          native_fork_disagreements=sum(r["native_outcome"]!=r["forced_outcome"] for r in elected))
    result=dict(summary=summary,rows=records,definition="True named bilateral contact is measured before the actual decision and is unavailable to the policy. A late denominator contains only starts that passed the early decision. Gained and lost compare the forced physical event at this stage against carrying for the full episode.")
    (root/"intent/gate_contact.json").write_text(json.dumps(result,indent=2)+"\n")
    return summary
