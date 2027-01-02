"""One time-limited secure A100. The watchdog and the creator share one identity lock."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

PROJECT = Path(__file__).resolve().parents[2]
STUDY = Path(os.environ.get("AKTOK_ARCHIVE", "/media/raghav/HardDrive1/ActionTokenisation")) / "libero_backend_v1" / "pi"
STATE = STUDY / "worker"
NAME = "aktok-libero-backend-v1-pi-20270102"
SKU = "NVIDIA A100-SXM4-80GB"
SERVICE = "aktok-libero-backend-pi-guard.service"
MAX_RATE = 2.19
HOURS = 10
HOST = PROJECT / "sim/libero_backend_v1_pi/host.sh"
REMOTE = "/workspace/libero_backend_v1"
LEDGER = STUDY.parents[1] / "runpod_ledger.log"
VOLUME_GB = 400


def utc():
    return datetime.now(timezone.utc).isoformat()


def read(name):
    return json.loads((STATE / name).read_text())


def save(name, value):
    path = STATE / name
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def graphql(query):
    result = subprocess.run(["bash", str(PROJECT / "probe/rp.sh"), query], capture_output=True, text=True, check=True)
    response = json.loads(result.stdout)
    if response.get("errors"):
        raise RuntimeError([x.get("message", "API error") for x in response["errors"]])
    return response["data"]


def named():
    rows = graphql("{myself{pods{id name costPerHr}}}")["myself"]["pods"]
    exact = [row for row in rows if row["name"] == NAME]
    if len(exact) > 1:
        raise ValueError("Ambiguous dedicated worker identity")
    return exact[0] if exact else None


def ledger(event, ident):
    with LEDGER.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(f"{utc()} {event} {ident} {NAME}\n")


@contextmanager
def lock():
    STATE.mkdir(parents=True, exist_ok=True)
    with (STATE / "lifecycle.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def close(reason):
    if (STATE / "retired.json").exists():
        return
    p = named()
    if not p and not (STATE / "receipt.json").exists():
        save("closed_without_worker.json", {"reason": reason, "utc": utc()})
        return
    if not (STATE / "receipt.json").exists():
        save("receipt.json", p)
        ledger("CREATE-RECONCILED", p["id"])
    ident = read("receipt.json")["id"]
    if p:
        if p["id"] != ident or p["name"] != NAME:
            raise ValueError("Owned worker identity changed")
        graphql("mutation{podTerminate(input:{podId:" + json.dumps(ident) + "})}")
    for _ in range(20):
        exact = graphql("{pod(input:{podId:" + json.dumps(ident) + "}){id name}}")["pod"]
        if exact is None and named() is None:
            save("retired.json", {"id": ident, "name": NAME, "reason": reason, "verified_absent": True, "utc": utc()})
            ledger("TERMINATE-VERIFIED", ident)
            return
        time.sleep(2)
    raise RuntimeError("Worker absence not yet verified")


def create():
    if any((STATE / p).exists() for p in ("clock.json", "receipt.json", "retired.json")) or named():
        raise ValueError("This single-use allocation has already been attempted")
    subprocess.run(["systemctl", "--user", "is-active", "--quiet", SERVICE], check=True)
    quota = graphql('{gpuTypes(input:{id:' + json.dumps(SKU) + '}){securePrice}}')["gpuTypes"][0]["securePrice"]
    if not quota or not 0 < quota <= MAX_RATE:
        raise ValueError("Secure SKU exceeds authorized price")
    clock = time.time()
    save("clock.json", {"created_utc": utc(), "deadline_epoch": clock + HOURS*3600, "gpu_rate_cap": MAX_RATE, "hard_hours": HOURS, "sku": SKU, "secure_quote": quota})
    public = (Path.home()/".runpod/ssh/runpodctl-ssh-key.pub").read_text().strip()
    query = ('mutation{podFindAndDeployOnDemand(input:{name:'+json.dumps(NAME)+',cloudType:SECURE,gpuCount:1,gpuTypeId:'+json.dumps(SKU)+
             ',minMemoryInGb:120,imageName:"runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404",containerDiskInGb:65,volumeInGb:'+str(VOLUME_GB)+',volumeMountPath:"/workspace",ports:"22/tcp",startSsh:true,supportPublicIp:true,env:[{key:"PUBLIC_KEY",value:'+json.dumps(public)+'}]}){id name costPerHr}}')
    try:
        p = graphql(query)["podFindAndDeployOnDemand"]
    except Exception:
        p = named()
        if not p:
            raise
    if p["name"] != NAME:
        raise ValueError("Unexpected provider name")
    save("receipt.json", {**p, "utc": utc(), "secure_quote": quota, "sku": SKU, "volume_gb": VOLUME_GB})
    ledger("CREATE", p["id"])
    if p.get("costPerHr") and p["costPerHr"] > MAX_RATE:
        close("hourly charge above cap")
        raise ValueError("Excessive actual price")
    print(p["id"], SKU, quota, flush=True)


def address():
    owned = read("receipt.json")
    p = graphql("{pod(input:{podId:"+json.dumps(owned["id"])+"}){id name runtime{ports{privatePort publicPort ip isIpPublic}}}}")["pod"]
    if p and p["name"] == NAME:
        for row in (p.get("runtime") or {}).get("ports", []):
            if row["isIpPublic"] and row["privatePort"] == 22:
                print(row["ip"], row["publicPort"])
                return
    raise RuntimeError("Dedicated SSH endpoint pending")


DRAIN_SECONDS = 45 * 60


def activity(command):
    """Query only job presence on our isolated worker; an unreachable worker is not idle."""
    if not (STATE / "address").exists():
        return None
    result = subprocess.run(["bash", str(HOST), command],
                            cwd=PROJECT,capture_output=True,text=True,timeout=30)
    return result.stdout.strip() if result.returncode == 0 else None


def guard():
    while True:
        with lock():
            if (STATE / "retired.json").exists() or (STATE / "closed_without_worker.json").exists():
                return
            if (STATE / "clock.json").exists():
                remaining = read("clock.json")["deadline_epoch"] - time.time()
                done = (STUDY / "verified.json").exists() and (STUDY / "release.json").exists()
                failed = (STUDY / "reconciled_idle_failure.json").exists()
                if done or failed or remaining <= DRAIN_SECONDS:
                    state = activity("set -e; cd "+REMOTE+"; mkdir -p activity; touch stop_new_work; "
                                     "if flock -n -x activity/work.lock true; then "
                                     "if nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | grep -q '[0-9]'; then echo gpu_active; "
                                     "else echo idle; fi; else echo work_active; fi")
                    save("drain.json", {"utc":utc(),"remaining_seconds":round(remaining),"remote":state,"verified_release":done,"reconciled_failure":failed})
                    if (done or failed) and state=="idle":
                        close("verified and quiescent" if done else "reconciled idle failure and verified transfer")
                        return
        time.sleep(15)


def cli():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("guard","create","address","retire"))
    action=parser.parse_args().action
    if action=="guard": guard()
    else:
        with lock():
            if action=="address": address()
            elif action=="create": create()
            else: close("explicit owner release")


if __name__ == "__main__":
    cli()
