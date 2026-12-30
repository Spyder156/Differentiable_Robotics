"""Publish four verified weight files atomically as a family in original-worker RAM."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
import zipfile

MODES=("fixed","direct","turn","conventional")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def local_packet(directory,path):
    family=json.loads(path.read_text())
    seed,steps=family["seed"],family["steps"]
    out=io.BytesIO()
    with zipfile.ZipFile(out,"w",compression=zipfile.ZIP_STORED) as z:
        z.writestr(path.name,path.read_bytes())
        for mode in MODES:
            base=f"{mode}_{seed}_{steps}"
            receipt=(directory/(base+".json")).read_bytes()
            meta=json.loads(receipt)
            raw=(directory/(base+".pt")).read_bytes()
            assert meta["sha256"]==family["models"][mode]==digest(raw)
            assert meta["schedule_sha256"]==family["training_schedule"]
            assert meta["calibration"]["threshold"]==family["thresholds"][mode]
            z.writestr(base+".json",receipt);z.writestr(base+".pt",raw)
    return out.getvalue()


def receive(root,until):
    root.mkdir(parents=True,exist_ok=True)
    handles=[]
    while line:=sys.stdin.buffer.readline():
        head=json.loads(line)
        if head.get("finished"):break
        raw=sys.stdin.buffer.read(head["size"])
        assert digest(raw)==head["sha256"]
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            family_name=head["family"]
            family=json.loads(z.read(family_name))
            for mode in MODES:
                base=f"{mode}_{family['seed']}_{family['steps']}"
                data=z.read(base+".pt");assert digest(data)==family["models"][mode]
                fd=os.memfd_create("fair-motion-native-model")
                with os.fdopen(os.dup(fd),"wb") as f:f.write(data)
                os.fchmod(fd,0o400);handles.append(fd)
                path=root/(base+".pt");tmp=path.with_suffix(".part")
                tmp.unlink(missing_ok=True);tmp.symlink_to(f"/proc/{os.getpid()}/fd/{fd}");tmp.replace(path)
                (root/(base+".json")).write_bytes(z.read(base+".json"))
            marker=root/family_name;tmp=marker.with_suffix(".part");tmp.write_bytes(z.read(family_name));tmp.replace(marker)
        print(head["sha256"],flush=True)
    while time.time()<until:time.sleep(min(20,max(.01,until-time.time())))


def send(a):
    remote=shlex.quote(a.remote)
    ssh=["ssh","-o","BatchMode=yes","-o","ServerAliveInterval=15","-i",str(a.identity),"-p",str(a.ssh_port),a.host]
    cmd=ssh+[f"cd {remote} && python code/family_stream.py receive --root models --until {a.until}"]
    p=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    seen=set()
    try:
        while time.time()<a.until and len(seen)<9:
            for file in sorted(a.root.glob("family_*_*.json")):
                if file.name in seen:continue
                raw=local_packet(a.root,file);h=digest(raw)
                p.stdin.write((json.dumps(dict(size=len(raw),sha256=h,family=file.name))+"\n").encode())
                p.stdin.write(raw);p.stdin.flush()
                assert p.stdout.readline().strip().decode()==h
                seen.add(file.name);print(file.name,h,flush=True)
            if len(seen)<9:time.sleep(4)
        p.stdin.write(b'{"finished":true}\n');p.stdin.flush();p.stdin.close()
        if p.wait()!=0:raise RuntimeError("original-worker asset holder exited early")
    finally:
        if p.poll() is None:p.terminate()

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("send","receive"))
    p.add_argument("--root",type=Path,required=True);p.add_argument("--until",type=int,required=True)
    p.add_argument("--remote");p.add_argument("--host");p.add_argument("--identity",type=Path);p.add_argument("--ssh-port",type=int)
    a=p.parse_args();receive(a.root,a.until) if a.mode=="receive" else send(a)
