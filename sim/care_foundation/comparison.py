"""Summarize only complete matched trials and bootstrap across task identities."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np


def audit(folder, split, arms, protocol):
    protocol["splits"]["reserve"] = protocol["reserve"]
    groups = defaultdict(list)
    details = []
    for task in protocol["tasks"]:
        for suite in protocol["suites"]:
            for layout in protocol["splits"][split]:
                name = f"{suite}_t{task}_i{layout}.npz"
                rows = {}
                initial = None
                for arm in arms:
                    path = folder / "outputs" / split / arm / name
                    with np.load(path) as data:
                        signature = data["initial"].tolist()
                        if initial is None:
                            initial = signature
                        assert initial == signature
                        steps = int(data["steps"])
                        cadence = 5 if arm == "fixed5" else 8
                        assert steps == len(data["actions"]) and int(data["calls"]) == (steps+cadence-1)//cadence
                        if arm != "fixed5":
                            assert np.array_equal(data["ticks"], np.arange(4,steps,8))
                        rows[arm] = dict(goal=int(data["success"]), steps=steps, calls=int(data["calls"]),
                                         interventions=int(data["changed"].sum()), opportunities=len(data["ticks"]),
                                         sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                details.append(dict(file=name, suite=suite, task=task, layout=layout, arms=rows))
                groups[(suite,task)].append(rows)
    summaries = {}
    rng = np.random.default_rng(371)
    picks = rng.integers(0,len(groups),(10000,len(groups)))
    for arm in arms:
        summary = {k:sum(d["arms"][arm][k] for d in details) for k in ("goal","steps","calls","interventions","opportunities")}
        summary["n"] = len(details)
        summary["suites"] = {s:sum(d["arms"][arm]["goal"] for d in details if d["suite"]==s) for s in protocol["suites"]}
        summaries[arm] = summary
    pairs = {}
    for test in arms:
        for control in arms:
            if test==control:
                continue
            deltas = np.array([[r[test]["goal"]-r[control]["goal"] for r in rows] for rows in groups.values()])
            pairs[f"{test}-{control}"] = dict(rescues=int((deltas==1).sum()), losses=int((deltas==-1).sum()),
                net_pp=float(100*deltas.mean()), ci95_pp=(100*np.quantile(deltas.mean(1)[picks].mean(1), [.025,.975])).tolist())
    return dict(split=split, arms=summaries, pairs=pairs, cases=details)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("--split",default="test")
    parser.add_argument("--arms",nargs="+",default=["fixed","learned","random"])
    args=parser.parse_args()
    protocol=json.loads((args.root/"protocol.json").read_text())
    if args.split=="confirmation":
        protocol["splits"]["confirmation"]=json.loads((args.root/"confirmation.json").read_text())["layouts"]
    report=audit(args.root,args.split,args.arms,protocol)
    (args.root/(args.split+"_audit.json")).write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!="cases"},indent=2))
