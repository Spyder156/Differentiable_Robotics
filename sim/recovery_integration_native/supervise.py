"""Run frozen native studies serially, using one replaceable remote checkpoint spool."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent

def sha(path):
    with path.open("rb")as stream:
        h=hashlib.sha256()
        for block in iter(lambda:stream.read(2**20),b""):h.update(block)
    return h.hexdigest()

def wait_for(test,end,message):
    print("Waiting for",message,flush=True)
    while not test():
        if time.time()>end:raise TimeoutError(message)
        time.sleep(8)

class Runner:
    def __init__(self,opts):
        self.a=opts;self.remote=opts.remote.rstrip("/");self.clock=opts.model/"gates/gates.pt"
        self.ssh=["ssh","-o","BatchMode=yes","-o","ServerAliveInterval=25","-i",str(opts.identity),"-p",str(opts.port)]
        self.dst=opts.host
    def execute(self,command):
        subprocess.run(self.ssh+[self.dst,command],check=True)
    def upload(self,local,remote):
        subprocess.run(["rsync","-a","--inplace","-e",shlex.join(self.ssh),str(local),self.dst+":"+remote],check=True)
    def track(self,command):
        env={"RECOVERY_INTEGRATION":self.remote,"INERTIA_V1C":self.a.camera,"OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1",
             "MKL_NUM_THREADS":"1","PYTHONPATH":self.remote+"/gates"}
        declaration=" ".join(f"{k}={shlex.quote(v)}"for k,v in env.items())
        shell=f"cd {shlex.quote(self.remote)} && flock native.mutex env {declaration} "+shlex.join(command)
        subprocess.run([sys.executable,str(HERE/"relay.py"),str(self.a.root),*self.ssh,self.dst,shell],check=True)
    def weight(self,tag):
        path=self.a.model/"models"/(tag+".pt");receipt=path.with_suffix(".json")
        wait_for(lambda:receipt.exists()and path.exists(),self.a.end,tag+" fit")
        r=json.loads(receipt.read_text());expected=r["checkpoint_sha256"]
        assert sha(path)==expected
        self.upload(path,self.remote+"/active.pt")
        q=shlex.quote(self.remote+"/active.pt")
        self.execute(f'test "$(sha256sum {q} | cut -d " " -f1)" = {shlex.quote(expected)}')
    def run(self,tag,policies):
        pending=[]
        for policy in policies:
            if len(list((self.a.root/"test/live"/(tag+"_"+policy)).glob("*.npz")))!=90:pending.append(policy)
        if not pending:return
        self.weight(tag)
        if set(pending)&{"signed","direct"}:
            receipt=self.a.model/"gates/weights_lock.json"
            wait_for(lambda:receipt.exists()and self.clock.exists(),self.a.end,"source-only gate weight lock")
            self.execute("mkdir -p "+shlex.quote(self.remote+"/gates"))
            self.upload(self.clock,self.remote+"/gates/gates.pt")
            for fname in ("gate.py","stream_clock.py"):self.upload(self.a.gate_code/fname,self.remote+"/gates/"+fname)
        known=self.a.root/"resume_live.txt";known.write_text("".join(str(p.relative_to(self.a.root))+"\n"for p in (self.a.root/"test/live").glob("*/*.npz")))
        self.upload(known,self.remote+"/resume_live.txt")
        self.track(["python","-u","study/live.py","--width",str(self.a.width),"--weights","active.pt","--tag",tag,"--policies",*pending,
                    "--gates","gates/gates.pt","--resume","resume_live.txt"])
    def stale(self):
        if len(list((self.a.root/"test/stale").glob("*.npz")))==90:return
        bank=self.a.root/"control_inputs/stale_bank.npz"
        subprocess.run([sys.executable,str(HERE/"stale.py"),"bank",str(self.a.root),str(bank)],check=True)
        self.upload(bank,self.remote+"/stale_bank.npz")
        self.track(["python","-u","study/stale.py","run","stale_bank.npz","--width",str(self.a.width)])
    def all(self):
        wait_for(lambda:len(list((self.a.root/"test/sealed").glob("*.npz")))==450,self.a.end,"750 registered source+target native futures")
        for f in ("live.py","stale.py","stream.py"):self.upload(HERE/f,self.remote+"/study/"+f)
        self.run("ordinary_11",["fixed"])
        for policy in ("fixed","signed","direct","always_early","always_late"):self.run("corrected_11",[policy])
        self.stale()
        for seed in (22,33):
            for tag in ("ordinary","corrected"):self.run(f"{tag}_{seed}",["fixed"])

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("model",type=Path)
    p.add_argument("--host",required=True);p.add_argument("--port",type=int,required=True);p.add_argument("--identity",type=Path,required=True)
    p.add_argument("--camera",required=True);p.add_argument("--remote",required=True);p.add_argument("--gate-code",type=Path,required=True)
    p.add_argument("--width",type=int,default=7);p.add_argument("--end",type=float,required=True)
    Runner(p.parse_args()).all()
