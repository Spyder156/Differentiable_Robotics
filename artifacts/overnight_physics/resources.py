"""Account for the wall time of the dedicated research workers from their own receipts."""
import argparse
import datetime as dt
import json
from pathlib import Path


def load_receipts(root,now,complete=False):
    general=root.parent/"overnight_physics_workers"
    paths={"Frozen motor clock":general/"clock","Joint motor and plan context":general/"policy",
           "Matched camera training and solver images":general/"vision","Physical-time controls":general/"recovery",
           "Camera dynamics":root/"camera/worker","Acquisition and recovery":root/"evidence/worker",
           "Motor attention and long instructions":root/"actor/worker","Regional camera and goal binding":root/"actor/contrast/worker"}
    if (general/"chart/native_worker.json").is_file():paths["Invertible camera chart"]=general/"chart"
    if (general/"dualview/native_worker.json").is_file():paths["Dual-view action policies"]=general/"dualview"
    rows=[]
    for role,folder in paths.items():
        create=json.loads((folder/"native_worker.json").read_text());p=create["pod"]
        start=dt.datetime.fromisoformat(create["created"]);closed=folder/"worker_retired.json"
        stop=now
        if closed.is_file():
            retired=json.loads(closed.read_text());assert retired["id"]==p["id"]
            stop=dt.datetime.fromisoformat(retired["utc"])
        else:assert not complete,role
        assert stop>=start and p["id"]!="irm18g4r43vnmm"
        rows.append(dict(role=role,id=p["id"],created=start.isoformat(),retired=stop.isoformat() if closed.is_file() else None,
            gpu_worker_hours=(stop-start).total_seconds()/3600,quoted_positive_hourly_rate=p["costPerHr"] or None))
    assert len(set(v["id"] for v in rows))==len(paths)
    report=dict(workers=rows,worker_hours=sum(v["gpu_worker_hours"] for v in rows),retired=sum(v["retired"] is not None for v in rows),
        scope="Dedicated worker wall time including setup, training, evaluation and archive verification. The protected original work pod is excluded. Some creation receipts return zero for the quoted rate; billing totals are unavailable from these records.")
    f=root/"resource_receipts.json";tmp=f.with_suffix(".part");tmp.write_text(json.dumps(report,indent=2));tmp.replace(f)
    print(f"{report['retired']}/{len(report['workers'])} retired; {report['worker_hours']:.2f} GPU-worker hours")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("--complete",action="store_true")
    a=p.parse_args();load_receipts(a.root,dt.datetime.now(dt.timezone.utc),a.complete)
