"""Write a bounded, checksummed native stream on the dataset drive; acknowledge durable artifacts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def connect(args):
    owner = args.root
    owner.mkdir(parents=True, exist_ok=True)
    identity = str(args.identity.expanduser())
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=15", "-i", identity,
           "-p", str(args.port), args.destination]
    root = shlex.quote(args.remote)
    known = [[p.parent.name, p.stem] for p in (owner/"trials").glob("*/*.npz")]
    if args.strong_tail_from is not None:
        if args.entry != "strong_lanes.py" or not 8 <= args.strong_tail_from < 40:
            raise ValueError("a strong tail assignment must select positions 8 through 39")
        roster = json.loads((owner / "protocol.json").read_text())["cases"][:args.strong_tail_from]
        excluded = [[tag, row["id"]] for row in roster for tag in ("strong_fixed_11", "strong_direct_11", "strong_turn_11")]
        # This ephemeral list restricts a producer's iterator. Only checksummed native output counts as evidence.
        known = known + excluded
    subprocess.run(ssh + [f"cat > {root}/resume.json"], input=json.dumps(known).encode(), check=True)
    command = (f"cd {root} && export PYTHONPATH=$PWD/code:{shlex.quote(args.actor_runtime)}:$PWD/inputs "
               f"OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl "
               f"LIBERO_CONFIG_PATH=/workspace/sim/cfg BASE_SIM_SERVER=$PWD/inputs/sim_server.py && "
               f"python -u code/{args.entry} . --port {args.native_port} --width {args.width} --until {args.until}")
    if args.primary_only:
        command += " --primary-only"
    log_name="strong_lanes.log" if args.entry=="strong_lanes.py" else ("constant6.log" if args.entry=="constant_control.py" else "engine.log")
    with (owner/log_name).open("ab") as log:
        proc = subprocess.Popen(ssh+[command], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log)
        try:
            while header := proc.stdout.readline():
                descriptor = json.loads(header)
                name = Path(descriptor["name"])
                assert not name.is_absolute() and ".." not in name.parts and name.suffix in (".json", ".npz")
                assert 0 < descriptor["size"] < 30_000_000
                target = owner/name
                target.parent.mkdir(parents=True, exist_ok=True)
                tmp = target.with_suffix(".part")
                remaining = descriptor["size"]
                sha = hashlib.sha256()
                with tmp.open("wb") as output:
                    while remaining:
                        block = proc.stdout.read(min(remaining, 2**20))
                        if not block:
                            raise EOFError("incomplete native trial")
                        output.write(block)
                        sha.update(block)
                        remaining -= len(block)
                    output.flush()
                    os.fsync(output.fileno())
                if descriptor["sha256"] != sha.hexdigest():
                    raise ValueError("native transfer digest mismatch")
                if target.exists():
                    assert digest(target) == sha.hexdigest(), target
                tmp.replace(target)
                with (owner/"transfer.jsonl").open("a") as manifest:
                    manifest.write(json.dumps(descriptor) + "\n")
                proc.stdin.write((sha.hexdigest()+"\n").encode())
                proc.stdin.flush()
        finally:
            proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("native producer did not exit successfully; see engine.log")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--remote", required=True)
    p.add_argument("--identity", type=Path, required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--destination", required=True)
    p.add_argument("--entry", choices=("rollouts.py","rollouts_next.py","stress_rollouts.py","strong_lanes.py","constant_control.py"), default="rollouts.py")
    p.add_argument("--actor-runtime", default="/tmp/aktok_recovery_integration/actor")
    p.add_argument("--native-port", type=int, default=27710)
    p.add_argument("--width", type=int, default=8)
    p.add_argument("--until", type=float, required=True)
    p.add_argument("--primary-only", action="store_true")
    p.add_argument("--strong-tail-from", type=int)
    connect(p.parse_args())
