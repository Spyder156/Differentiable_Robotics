"""Durably receive named NPZ receipts on HDD while the simulator remains disk-bounded."""
import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

def receive(root,command):
    root.mkdir(parents=True,exist_ok=True)
    with (root/"native.log").open("ab",buffering=0) as log, subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log) as proc:
        while True:
            header=proc.stdout.readline()
            if not header:break
            meta=json.loads(header);dst=root/meta["name"];assert root.resolve() in dst.resolve().parents
            data=proc.stdout.read(meta["size"]);sha=hashlib.sha256(data).hexdigest()
            assert len(data)==meta["size"] and sha==meta["sha"]
            dst.parent.mkdir(parents=True,exist_ok=True)
            tmp=dst.with_suffix(".part")
            with tmp.open("wb") as f:f.write(data)
            tmp.replace(dst)
            with (root/"transfer.jsonl").open("a") as f:f.write(json.dumps(meta)+"\n")
            proc.stdin.write((sha+"\n").encode());proc.stdin.flush()
        status=proc.wait()
        if status:raise SystemExit(status)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("remote",nargs=argparse.REMAINDER)
    a=p.parse_args();receive(a.root,a.remote)
