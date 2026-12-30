"""Lock the original source receipts and use one available inference slot only after all primary panels."""
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from angle_dispatch import seal, sha
from contact_dispatch import send
from mirror import BASE, REMOTE, write
from optional import optional_lane
from quota_dispatch import receive

SOURCE = Path(__file__).parent
DEMO = BASE / "demonstrations"
OUT = DEMO / "literal_cross"
CLOCKS = ("magnitude", "magnitude_stop")
MOTORS = (*CLOCKS, "fixed")
SEEDS = (11,22,33)


def summarize(reports):
    output = {}
    for split in ("unseen", "validation"):
        rows = [row for report in reports for row in report["rows"] if row["split"]==split]
        tasks = sorted({row["task"] for row in rows})
        bootstrap = np.random.default_rng(6584).integers(len(tasks),size=(10000,len(tasks)))
        summary = {}
        for recipient in MOTORS:
            groups = {task:[r for r in rows if r["task"]==task] for task in tasks}
            measures = {}
            for clock in CLOCKS:
                metric = {}
                counts = []
                for report in reports:
                    rr = [r for r in report["rows"] if r["split"]==split]
                    counts.append(sum(r["crossed"][clock+"/"+recipient]["own"]["calls"] for r in rr))
                for key in ("arm", "jaw", "combined"):
                    table = []
                    for task in tasks:
                        group = groups[task]
                        weights = [r["ticks"] for r in group]
                        entries = [r["crossed"][clock+"/"+recipient] for r in group]
                        original = np.average([e["own"][key] for e in entries], weights=weights)
                        permutations = np.average([e["permutations"][key] for e in entries], axis=0, weights=weights)
                        table.append(np.r_[original,permutations])
                    table = np.asarray(table)
                    metric[key] = dict(own=float(table[:,0].mean()),permutation=float(table[:,1:].mean()),
                                       by_task=(table[:,0]-table[:,1:].mean(1)).tolist(),
                                       permutation_task_means=table[:,1:].mean(0).tolist())
                measures[clock]=dict(calls_by_seed=counts,metrics=metric)
            paired = {}
            for key in ("arm", "jaw", "combined"):
                delta = np.array(measures[CLOCKS[0]]["metrics"][key]["by_task"]) - np.array(measures[CLOCKS[1]]["metrics"][key]["by_task"])
                paired[key]=dict(estimate=float(delta.mean()), task_interval=np.quantile(delta[bootstrap].mean(1),[.025,.975]).tolist(),
                                 tasks=tasks,by_task=delta.tolist())
            fixed_reference=np.mean([np.average([r["at10"][recipient]["arm"]for r in g],weights=[r["ticks"]for r in g])for g in groups.values()])
            summary[recipient]=dict(at10_arm=float(fixed_reference), clocks=measures, credited_minus_stopped_placement=paired)
        output[split]=dict(task_count=len(tasks), episodes=len(rows)//len(reports), controls=sum(r["ticks"] for r in rows)//len(reports), recipients=summary)
    return output


def main():
    requirements = ("intact/archive_verified.json","bridge/archive_verified.json","contact/complete.json",
                    "demonstrations/scale/complete.json","native/backbone_comparison/matched16.json")
    OUT.mkdir(parents=True,exist_ok=True)
    for key in requirements:
        if not (BASE / key).is_file():
            raise RuntimeError("Primary panel still pending: "+key)
    protocol = SOURCE/"literal_cross_protocol.json"
    roster = DEMO/"roster.json"
    examples = json.loads(roster.read_text())["cases"]
    checkpoint = {}
    schedules = {}
    for seed in SEEDS:
        checkpoint[seed] = {name:(BASE/"curvature" if name in CLOCKS else BASE)/"models"/f"{name}_{seed}_9600.pt" for name in MOTORS}
        schedules[seed] = {name:DEMO/f"{name}_{seed}_9600.json" for name in CLOCKS}
    seal(OUT/"input_lock.json", dict(protocol=sha(protocol),roster=sha(roster),
         requirements={key:sha(BASE/key) for key in requirements},
         source={name:sha(SOURCE/name) for name in ("literal_cross_remote.py","literal_cross_dispatch.py","quota_remote.py","demo_metrics.py")},
         weights={seed:{name:sha(p) for name,p in paths.items()} for seed,paths in checkpoint.items()},
         schedules={seed:{name:sha(p) for name,p in paths.items()} for seed,paths in schedules.items()}))
    write(OUT/"protocol.json",protocol.read_bytes())
    subprocess.run(REMOTE+["cat > /tmp/fair_motion_models/literal_cross_remote.py"],input=(SOURCE/"literal_cross_remote.py").read_bytes(),check=True)
    reports=[]
    for seed in SEEDS:
        output=OUT/f"seed_{seed}.json"
        if not output.exists():
            clocks = {name:{str(r["episode"]):{key:r[key] for key in ("own","same_gaps","starts")}
                           for r in json.loads(p.read_text())["rows"]} for name,p in schedules[seed].items()}
            config = dict(seed=seed, cases=examples, clocks=clocks, weights={name:sha(path)for name,path in checkpoint[seed].items()})
            with optional_lane(), (OUT/"run.log").open("ab",buffering=0) as log, subprocess.Popen(
                REMOTE+["cd /tmp/fair_motion_models && OMP_NUM_THREADS=1 python -u literal_cross_remote.py"],
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log) as job:
                send(job,json.dumps(config).encode())
                for name in MOTORS:send(job,checkpoint[seed][name].read_bytes())
                data=receive(job);assert job.wait()==0
            write(output,data)
        report=json.loads(output.read_text())
        assert len(report["rows"])==94 and report["seed"]==seed
        reports.append(report)
    seal(OUT/"summary.json",dict(lock=sha(OUT/"input_lock.json"),seeds=SEEDS,
                              inputs={seed:sha(OUT/f"seed_{seed}.json") for seed in SEEDS},splits=summarize(reports)))


if __name__ == "__main__":
    main()
