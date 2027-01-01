"""End a finished or stalled private study worker after mirroring its scientific outputs."""
import hashlib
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


def science_processes():
    # Read only the count outside the worker. A service waiting for its final
    # source/rollout stage counts as active, even if its GPU is currently idle.
    remote = """python - <<'PYREMOTE'
from pathlib import Path
import os
total=0
for proc in Path('/proc').glob('[0-9]*'):
    try:
        args=(proc/'cmdline').read_bytes().split(b'\\0')
        if not args or b'python' not in os.path.basename(args[0]) or proc.name==str(os.getpid()):continue
        root=Path(os.readlink(proc/'cwd'))
        if root.is_relative_to('/workspace/intention_study') or any(b'intention_study' in a or a.endswith(b'.py') and any(s in a for s in (b'native',b'train',b'return',b'object_',b'sim_checked')) for a in args[1:]):total+=1
    except (FileNotFoundError,PermissionError,ProcessLookupError):pass
print(total)
PYREMOTE"""
    ret=subprocess.run(["bash","sim/intention_study/host.sh",remote],capture_output=True,text=True,timeout=35)
    return int(ret.stdout.strip()) if ret.returncode==0 and ret.stdout.strip().isdigit() else None


def main():
    folder = worker.ROOT
    receipt = folder / "receipt.json"
    if not receipt.exists() or (folder / "retired.json").exists():
        return
    pod = worker.lookup(json.loads(receipt.read_text())["id"])
    if not pod:
        retire("Provider already removed our receipted worker")
        return
    if pod["name"] != worker.NAME:
        raise RuntimeError("Worker name mismatch")
    runtime = pod.get("runtime")
    now = time.time()
    study=folder.parent
    proofs=[study/name for name in ("fit.archived.json","extra.archived.json","native.archived.json","return.archived.json",
                                    "object_evidence/verified.json","mug_evidence/verified.json","intention_parts.json",
                                    "queue_clock/verified.json","allocation60/verified.json")]
    if runtime and all(p.is_file() and p.stat().st_mtime>=receipt.stat().st_mtime for p in proofs):
        if science_processes()!=0 or any(g.get("gpuUtilPercent",0) for g in runtime.get("gpus",[])):
            return
        manifest={}
        for p in proofs:
            buf=p.read_bytes()
            if not json.loads(buf):raise RuntimeError(f"Empty scientific receipt {p.name}")
            manifest[str(p.relative_to(study))]=hashlib.sha256(buf).hexdigest()
        worker.save(study/"verified_complete.json",dict(worker=pod["id"],archive=manifest,utc=worker.stamp()))
        retire("All roles have verified archives, zero science processes and idle GPU")
        return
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
    if science_processes()!=0:
        return
    ip, port = (folder / "address").read_text().split()
    ssh = f"ssh -o BatchMode=yes -o ConnectTimeout=10 -o UserKnownHostsFile={folder}/known_hosts -i {Path.home()}/.runpod/ssh/runpodctl-ssh-key -p {port}"
    subprocess.run(["rsync", "-rlt", "--safe-links", "--timeout=40", "--exclude=data", "--exclude=assets", "--exclude=.venv",
        "-e", ssh, f"root@{ip}:/workspace/intention_study/", str(folder.parent / "stalled_archive") + "/"], check=True, timeout=1200)
    retire("Idle for 35 minutes, no fit or rollout processes, research folder mirrored")


if __name__ == "__main__":
    main()
