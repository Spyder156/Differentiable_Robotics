"""Freeze source/target physics and the five real continuations before collection."""
import argparse
import hashlib
import json
from pathlib import Path

ARMS = ("carry", "early_refresh", "late_refresh", "early_retry", "late_retry")
MODES = ("nominal", "offset_near", "offset_far", "slick", "slip")
EXCLUDED = {6, 8, 9, 14, 17, 18, 21, 23, 24, 27, 32, 34, 35, 36, 38, 39, 40, 41, 42, 47}
def key(s):
    return hashlib.sha256(s.encode()).hexdigest()

def register(ref, actor, out):
    tasks = json.loads((ref/"recovery/protocol.json").read_text())["tasks"]
    sources = {x["key"]: x for x in json.loads((ref/"protocol.json").read_text())["sources"]}
    order = sorted(set(range(50))-EXCLUDED,key=lambda i:key(f"on-policy-queued-recovery-layout-v1/{i}"))
    rows = []
    for split, layouts in (("source",order[:2]),("test",order[2:4])):
        for layout in layouts:
            for mode in MODES:
                for task, meta in tasks.items():
                    if split=="source" and meta["heldout"]:
                        continue
                    phase=sources[meta["source_case"]]["targets"][meta["target_idx"]]
                    rows.append(dict(id=f"{task}_i{layout:02}_{mode}",split=split,init=layout,mode=mode,task_name=task,
                                     seed=int(key(f"native-recovery-seed/{task}/{layout}")[:8],16),
                                     phases=phase,meta=meta))
    spec=dict(layouts={"source":order[:2],"test":order[2:4]},rows=rows,arms=ARMS,excluded=sorted(EXCLUDED),
            actor_sha256=hashlib.sha256(actor.read_bytes()).hexdigest(),
            opportunity="First tick 5 mod 10, >=15, with open applied jaw and closing in remaining committed commands; deadline nearest midchunk to reference close minus six. Late is early plus reference lift lag rounded to ten, minimum ten.",
            recovery="First eight open/lift, then fixed source reference task-specific image matching and state servo for remaining horizon. Reference recordings include named object selection and source phase labels.",
            fresh="One extra current-observation ACT proposal at the opportunity. Execute the first five actions, then resume original cadence on the now-changed history.",
            eligibility="If terminal precedes opportunity keep all five outcomes, interval marked unavailable.")
    out.mkdir(parents=True,exist_ok=True)
    (out/"protocol.json").write_text(json.dumps(spec,indent=2)+"\n")
    print(spec["layouts"],len(rows),spec["actor_sha256"])
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("ref",type=Path);p.add_argument("actor",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();register(a.ref,a.actor,a.out)
