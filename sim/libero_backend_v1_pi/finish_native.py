"""Monitor signed local records; build final figures and verify optional native cohorts."""
import csv
import hashlib
import json
from pathlib import Path
import os
import time

from gallery import render
from verify import verify
from matched_source import expected


ROOT=Path(os.environ.get("AKTOK_ARCHIVE","/media/raghav/HardDrive1/ActionTokenisation"))/"libero_backend_v1/pi"
EXTRAS=(("timing_trials","timing_fixed5.csv",80),("confirmation_trials","confirmation.csv",160),
        ("cost_trials","cost_control.csv",80))


def rows(name):
    path=ROOT/name
    if not path.is_file():return []
    with path.open() as stream:return list(csv.DictReader(stream))


def write(path,doc):
    tmp=path.with_suffix(".partial");tmp.write_text(json.dumps(doc,indent=2));tmp.replace(path)


def optional(name,table,expected,primary):
    folder=ROOT/"native"/name
    marker=folder/"hdd_verified.json"
    if marker.exists():return
    results=rows(table)
    if len(results)!=expected:return
    groups={}
    for row in results:
        groups.setdefault((row["arm"],row["step"]),[]).append(row)
    if not all((folder/arm/f"step{int(step):06d}"/"verified.json").is_file() for arm,step in groups):return
    first={};counts={}
    for (arm,step),group in groups.items():
        assert len(group)==80
        producer=folder/arm/f"step{int(step):06d}"/"verified.json"
        receipt=json.loads(producer.read_text())
        assert receipt["cases"]==80 and set(receipt["files"])=={r["case_id"] for r in group}
        for row in group:
            cid=row["case_id"]
            assert row["raw_sha256"]==receipt["files"][cid] and row["checkpoint_sha256"]==receipt["checkpoint_sha256"]
            assert first.setdefault(cid,row["initial_sha256"])==row["initial_sha256"]
            if name!="confirmation_trials":
                assert primary[cid]==row["initial_sha256"]
        counts[arm]=dict(episodes=len(group),successes=sum(int(r["success"]) for r in group),
                         actual_controls=sum(int(r["control_steps"]) for r in group),
                         actual_plans=sum(int(r["plans"]) for r in group),checkpoint=receipt["checkpoint_sha256"])
    write(marker,dict(trajectories=expected,groups=counts,csv_sha256=hashlib.sha256((ROOT/table).read_bytes()).hexdigest(),
                      matched_resets=len(first),primary_comparators=name!="confirmation_trials"))


def run():
    while not (ROOT/"worker/retired.json").exists():
        held=rows("held.csv");source=rows("source_returns.csv")
        if len(held)==720 and len(source)==expected(ROOT):
            if not (ROOT/"primary_verified.json").is_file():
                try:verify(ROOT)
                except FileNotFoundError:time.sleep(10);continue
            if not (ROOT/"native/gallery/index.html").is_file():render(ROOT)
            primary={r["case_id"]:r["initial_sha256"] for r in held}
            for name,table,count in EXTRAS:optional(name,table,count,primary)
        time.sleep(20)


if __name__=="__main__":run()
