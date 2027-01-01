"""End a finished or stalled private study worker after mirroring its scientific outputs."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

repo = Path(__file__).resolve().parents[2]
os.chdir(repo)
os.environ["AKTOK_WORKER_STUDY"] = "intention"
sys.path.insert(0, str(repo / "sim/attention_resume"))
import worker


def retire(reason):
    worker.save(worker.ROOT / "shutdown_reason.json", {"reason": reason, "utc": worker.stamp()})
    subprocess.run([sys.executable, "sim/attention_resume/worker.py", "retire"], check=True)


def main():
    folder = worker.ROOT
    receipt = folder / "receipt.json"
    if not receipt.exists() or (folder / "retired.json").exists():
        return
    if (folder.parent / "verified_complete.json").exists():
        retire("Final local scientific archive verified")
        return
    pod = worker.lookup(json.loads(receipt.read_text())["id"])
    if not pod:
        retire("Provider already removed our receipted worker")
        return
    if pod["name"] != worker.NAME:
        raise RuntimeError("Worker name mismatch")
    runtime = pod.get("runtime")
    now = time.time()
    if not runtime and not (folder / "address").exists():
        if now - receipt.stat().st_mtime > 18 * 60:
            retire("No runtime or SSH endpoint after startup window")
        return
    cmd = """p=/workspace/intention_study; if test -d "$p"; then find "$p" -type f \\( -name '*.pt' -o -name '*.json' -o -name '*.npz' -o -name '*.log' -o -name '*.jsonl' \\) -printf '%T@ %s\\n' | sort -nr | head -1; fi"""
    probe = subprocess.run(["bash", "sim/intention_study/host.sh", cmd], capture_output=True, text=True, timeout=35)
    file = folder / "activity.json"
    state = json.loads(file.read_text()) if file.exists() else {}
    line = probe.stdout.strip()
    busy = any(g.get("gpuUtilPercent", 0) for g in (runtime or {}).get("gpus", []))
    progress = state.get("last_progress", receipt.stat().st_mtime)
    if busy or (probe.returncode == 0 and line and line != state.get("latest")):
        progress = now
    worker.save(file, dict(last_progress=progress, latest=line or state.get("latest"), gpu_busy=busy, utc=worker.stamp()))
    if probe.returncode or now - progress < 35 * 60:
        return
    # Keep a quiet, still-running fit or simulation. A blocked job is inspected by the study owner.
    check = subprocess.run(["bash", "sim/intention_study/host.sh",
        "ps -eo comm,args | awk '$1 ~ /^python/ && $0 ~ /(train|native|return|rollout).*py/ {n++} END {print n+0}'"],
        capture_output=True, text=True, timeout=35)
    if check.returncode or not check.stdout.strip().isdigit() or int(check.stdout.strip()):
        return
    ip, port = (folder / "address").read_text().split()
    ssh = f"ssh -o BatchMode=yes -o ConnectTimeout=10 -o UserKnownHostsFile={folder}/known_hosts -i {Path.home()}/.runpod/ssh/runpodctl-ssh-key -p {port}"
    subprocess.run(["rsync", "-rlt", "--safe-links", "--timeout=40", "--exclude=data", "--exclude=assets", "--exclude=.venv",
        "-e", ssh, f"root@{ip}:/workspace/intention_study/", str(folder.parent / "stalled_archive") + "/"], check=True, timeout=1200)
    retire("Idle for 35 minutes, no fit or rollout processes, research folder mirrored")


if __name__ == "__main__":
    main()
