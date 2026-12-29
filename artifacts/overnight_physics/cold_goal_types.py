"""Describe which native task labels were already represented in the opposite fold."""
import json
from pathlib import Path
import sys

import numpy as np


def profile(study):
    root=study/"short_holdout"
    panel=root/"seed_panel_2"
    scores=json.loads((panel/"scores.json").read_text())
    rows=json.loads((panel/"rows.json").read_text())
    registry={}
    for r in rows:
        if r["arm"]!="turn_dynamic" or r["seed"]!=11 or r["fold"]!=0:continue
        key=(r["suite"],r["task"])
        with np.load(root/r["relpath"]) as z:
            registry[key]=dict(targets=sorted(str(n) for n in z["objects"][z["terminals"]]),
                               clauses=sorted(tuple(p) for p in json.loads(str(z["goals"]))),text=r["instruction"])
    assert len(registry)==30
    groups={}
    labels={}
    for fold in (0,1):
        source={(r["suite"],r["task"]) for r in rows if r["fold"]==fold and r["exposure"]=="familiar"}
        unseen={(r["suite"],r["task"]) for r in rows if r["fold"]==fold and r["exposure"]=="unseen"}
        assert len(source)==len(unseen)==15 and not source&unseen
        for task in unseen:
            obj=registry[task]
            if not obj["targets"]:group="fixture"
            elif any(registry[k]["clauses"]==obj["clauses"] for k in source):group="same_goal_clause"
            elif any(registry[k]["targets"]==obj["targets"] for k in source):group="same_subject_new_clause"
            else:group="new_subject"
            labels[task]=group
    for arm in ("turn_dynamic","turn_fixed","direct_dynamic","fixed_fixed"):
        for exposure in ("familiar","unseen"):
            for tag in sorted(set(labels.values())):
                take=[r for r in rows if r["arm"]==arm and r["exposure"]==exposure and labels[r["suite"],r["task"]]==tag]
                groups[f"{arm}/{exposure}/{tag}"]=dict(n=len(take),tasks=len({(r["suite"],r["task"]) for r in take}),
                    success=sum(r["success"] for r in take),target_lifts=sum(r["lift"] for r in take),
                    wrong_without_target=sum(r["other_lift"] and not r["lift"] and r["has_subject"] for r in take))
    records=[{"suite":k[0],"task":k[1],"training_relation":labels[k],**registry[k]} for k in sorted(registry)]
    out=dict(scope="Evaluation-only classification from native task goal predicates and target identities. Matching a clause does not imply the same scene or referring expression. 'New subject' means not a required target in those fifteen source tasks; it can still be visible as a distractor. No labels entered training.",
             registry=records,groups=groups,physical_starts=scores["cross_exposure_same_4_part_start"])
    (panel/"native_goal_types.json").write_text(json.dumps(out,indent=2)+"\n")
    return out


if __name__=="__main__":
    print(json.dumps(profile(Path(sys.argv[1]))["groups"],indent=1))

