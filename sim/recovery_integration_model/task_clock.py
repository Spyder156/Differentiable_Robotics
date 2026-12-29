"""Post-hoc task-only clock comparison, enumerating every source tie-breaking convention."""
from collections import defaultdict
from itertools import permutations
import json

import numpy as np

from actuator_study import HERE
from drive import json_file
from prepare import digest


def compare():
    spec=json.loads((HERE/"protocol.json").read_text());source=json.loads((HERE/"source_manifest.json").read_text())["returns"]
    cases=json.loads((HERE/"results.json").read_text())["cases"]
    aliases={"fixed":"carry","always_early":"early_refresh","always_late":"late_refresh"}
    enroll=defaultdict(list);test=defaultdict(list)
    for r in spec["rows"]:
        if r["split"]=="calibration":enroll[r["task_name"]].append(source[r["id"]])
    for c in cases:test[c["task"]].append(c)
    study=[]
    for policy_set in (tuple(aliases),("always_early","always_late")):
        for ranking in permutations(policy_set):
            def select(rows):return max(ranking,key=lambda k:sum(v[aliases[k]]for v in rows))
            fallback=select(list(source.values()));lookup={task:select(rows)for task,rows in enroll.items()}
            selected=[c["per"][lookup.get(c["task"],fallback)]for c in cases]
            study.append(dict(priority=ranking,eligible_actions=policy_set,source_lookup=lookup,unseen_fallback=fallback,
                              success=sum(r["success"]for r in selected),elective=sum(r["extra"]for r in selected)))
    allocation={};upper={}
    for task,cell in test.items():
        upper[task]=dict(one_time_for_instruction=max(sum(r["per"][k]["success"]for r in cell)for k in aliases),
                         unconstrained=sum(max(r["per"][k]["success"]for k in aliases)for r in cell))
    for m in ("signed","direct","transfer_signed","transfer_direct","signed_paid","direct_paid"):
        same={task:len({r["per"][m]["choice"]for r in cell})==1 for task,cell in test.items()}
        expectation=sum(sum(np.mean([c["per"][d["per"][m]["choice"]]["success"]for d in cell])for c in cell)for cell in test.values())
        allocation[m]=dict(same_choice_for_all_conditions=same,expected_goals_exchanging_within_instruction=expectation,
                            actual=sum(c["per"][m]["success"]for c in cases))
    json_file(HERE/"posthoc_task_clock.json",dict(analysis_status="Exploratory analysis after fresh results were known. No model or original decision was changed.",
           source=digest(HERE/"source_manifest.json"),results=digest(HERE/"results.json"),source_task_lookups=study,
           within_instruction_exchange=allocation,task_hindsight_capacity=upper))


if __name__=="__main__":compare()
