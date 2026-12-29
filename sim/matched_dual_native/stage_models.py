"""Deploy source-frozen actors without retaining scientific data on the worker disk."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import time

def run(args):
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=15", "-i", str(args.identity.expanduser()),
           "-p", str(args.port), args.destination]
    deployed = set()
    tags = {f"{m}_{s}" for m in ("fixed", "turn", "direct") for s in (11, 22, 33)}
    tags.update({"reward_fixed_direct_11", "reward_fixed_turn_11", "reward_own_direct_11", "reward_own_turn_11"})
    if args.final_only:
        tags = {"reward_final100_turn_11","reward_final100_direct_11"}
    if args.own_only:
        tags = {"reward_own_direct_11", "reward_own_turn_11"}
    if args.mature:
        tags = {"mature_"+m+"_11" for m in ("fixed","direct","turn")}
    dest = shlex.quote(args.remote)
    scratch = shlex.quote(args.scratch)
    subprocess.run(ssh + [f"mkdir -p {dest}/models {scratch}"], check=True)
    while time.time() < args.until and deployed != tags:
        for tag in sorted(tags - deployed):
            path = args.source / (tag.removeprefix("mature_") + ".pt")
            marker = path.with_suffix(".json")
            if not path.exists() or not marker.exists():
                continue
            expected = json.loads(marker.read_text())
            data = path.read_bytes()
            checksum = hashlib.sha256(data).hexdigest()
            # Fit receipt format is fixed for the new motors and source return heads.
            assert checksum in (expected.get("sha256"), expected.get("weights"), expected.get("checkpoint_sha256")), tag
            blob = (json.dumps(dict(sha256=checksum, training_receipt=hashlib.sha256(marker.read_bytes()).hexdigest(),
                                    source=expected), sort_keys=True, indent=2)+"\n").encode()
            pt = f"{scratch}/{tag}.pt"
            command = (f"set -e; cat > {pt}.part; echo '{checksum}  '{pt}.part | sha256sum -c - >/dev/null; "
                       f"mv {pt}.part {pt}; ln -sfn {pt} {dest}/models/{tag}.pt")
            subprocess.run(ssh+[command], input=data, check=True)
            command = f"cat > {dest}/models/{tag}.part && mv {dest}/models/{tag}.part {dest}/models/{tag}.ready"
            subprocess.run(ssh+[command], input=blob, check=True)
            deployed.add(tag)
            print(tag, checksum, flush=True)
        time.sleep(2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("--remote", required=True)
    p.add_argument("--scratch", required=True)
    p.add_argument("--identity", type=Path, required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--destination", required=True)
    p.add_argument("--until", type=float, required=True)
    p.add_argument("--mature", action="store_true")
    p.add_argument("--own-only", action="store_true")
    p.add_argument("--final-only", action="store_true")
    run(p.parse_args())
