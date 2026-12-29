"""Release the named native lane only after its experiments and worker processes have returned."""
import argparse
import datetime
import hashlib
import json
import subprocess
import time
from pathlib import Path


def expected():
    sizes={"test/stale":90}
    for seed in (11,22,33):
        for tag in ("ordinary","corrected"):sizes[f"test/live/{tag}_{seed}_fixed"]=90
    for mode in ("signed","direct","always_early","always_late"):sizes["test/live/corrected_11_"+mode]=90
    for mode in ("carry","early_active","late_active"):sizes["intent/calibration/"+mode]=60
    for mode in ("early_active","late_active","signed","direct"):sizes["intent/test/"+mode]=90
    for mode in ("early_neutral","late_neutral"):sizes["intent/test/"+mode]=18
    sizes["intent/test/late_reflex"]=45
    assert sum(sizes.values())==1611
    return sizes


def status(unit):
    result=subprocess.run(["systemctl","--user","show",unit,"-p","ActiveState","-p","Result","-p","ExecMainStatus"],
                          stdout=subprocess.PIPE,text=True,check=True)
    return dict(line.split("=",1) for line in result.stdout.strip().splitlines())


def main(args):
    sizes=expected();units=("aktok-integration-option","aktok-integration-reflex","aktok-integration-followups-locked")
    while datetime.datetime.now(datetime.timezone.utc)<args.deadline:
        counts={name:len(list((args.root/name).glob("*.npz"))) for name in sizes}
        if any(counts[name]>n for name,n in sizes.items()):raise ValueError("Unexpected native roster size")
        if counts!=sizes:time.sleep(5);continue
        services={unit:status(unit) for unit in units}
        if any(s["ActiveState"]=="failed" for s in services.values()):raise RuntimeError(services)
        if any(s["ActiveState"]!="inactive" or s["Result"]!="success" or s["ExecMainStatus"]!="0" for s in services.values()):
            time.sleep(2);continue
        if args.remote_probe and subprocess.run(args.remote_probe).returncode!=0:
            time.sleep(2);continue
        log=args.root/"transfer.jsonl";recorded={d["name"] for d in map(json.loads,log.read_text().splitlines())}
        for directory in sizes:
            assert all(str(f.relative_to(args.root)) in recorded for f in (args.root/directory).glob("*.npz"))
        receipt=dict(native_futures=1611,primary_futures=750,sentinels=2,slots_released=7,native_mutex_free=bool(args.remote_probe),
                     release_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),conditions=counts,
                     producer_services=services,transfer_log_sha256=hashlib.sha256(log.read_bytes()).hexdigest())
        dest=args.root/"native_lane_released.json";tmp=dest.with_suffix(".part")
        tmp.write_text(json.dumps(receipt,indent=2)+"\n");tmp.replace(dest)
        print(receipt["release_utc"]);return
    raise TimeoutError("Native lane is still occupied or the final evidence did not arrive")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path)
    p.add_argument("--deadline",required=True,type=datetime.datetime.fromisoformat)
    p.add_argument("--remote-probe",nargs=argparse.REMAINDER)
    main(p.parse_args())
