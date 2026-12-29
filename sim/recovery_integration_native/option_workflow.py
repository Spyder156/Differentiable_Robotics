"""Keep enrollment, source ACT fitting, fresh payoff calibration and frozen test execution separate."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile
import time
import numpy as np
from supervise import HERE,Runner,sha,wait_for

def source_asset(root,path):
    cases=[r for r in json.loads((root/"protocol.json").read_text())["rows"]if r["split"]=="source"]
    roster=[]
    with tarfile.open(path,"w")as archive:
        for row in cases:
            for arm in ("early_retry","late_retry"):
                p=root/"source/branches"/(row["id"]+"_"+arm+".npz")
                with np.load(p)as f:
                    if int(f["fork"])<0 or not bool(f["success"]):continue
                    record={k:f[k]for k in ("arm","success","fork","z","q","prev","ticks","a","id","task_index")}
                buf=io.BytesIO()
                np.savez_compressed(buf,**record)
                data=buf.getbuffer();entry=tarfile.TarInfo(p.name);entry.size=len(data)
                archive.addfile(entry,io.BytesIO(data))
                roster.append(dict(id=row["id"],arm=arm,source_file=sha(p),teaching_arrays=hashlib.sha256(data).hexdigest()))
    path.with_suffix(".json").write_text(json.dumps(roster,indent=2)+"\n")
    return roster

def gate_inputs(root):
    d=root/"intent";dest=d/"gates";dest.mkdir(exist_ok=True)
    rows=json.loads((d/"protocol.json").read_text())["calibration"]
    tables={"ids":[]};goals={}
    for row in rows:
        rid=row["id"];tables["ids"].append(rid);goals[rid]={}
        with np.load(d/"calibration/features"/(rid+".npz"))as f:
            for k in ("emission","queue","age","language","available","times"):tables.setdefault(k,[]).append(f[k])
        for mode in ("carry","early_active","late_active"):
            with np.load(d/"calibration"/mode/(rid+".npz"))as f:goals[rid][mode]=int(f["success"])
    np.savez_compressed(dest/"source_features.npz",**{k:np.stack(v)for k,v in tables.items()})
    (dest/"source_manifest.json").write_text(json.dumps(dict(returns=goals,source=rows,actor_sha=sha(d/"models/option11.pt")),indent=2)+"\n")

def all_inputs(root):
    spec=json.loads((root/"intent/protocol.json").read_text());vals={}
    for rid in spec["target"]:
        with np.load(root/"test/observations"/(rid+".npz"))as f:
            for k in ("a","q","initial","launch","proposal"):vals[rid+"__"+k]=f[k]
    out=root/"intent/common_inputs.npz";np.savez_compressed(out,**vals);return out

class OptionWorkflow(Runner):
    def download(self,path,local):
        subprocess.run(["rsync","-a","--inplace","-e",shlex.join(self.ssh),self.dst+":"+self.remote+"/"+path,str(local)],check=True)
    def train(self):
        out=self.a.root/"intent";models=out/"models";models.mkdir(exist_ok=True)
        if (models/"weights_lock.json").exists():return
        wait_for(lambda:len(list((self.a.root/"source/branches").glob("*.npz")))==300,self.a.end,"all original actuator-teaching branches")
        bundle=out/"source_teaching.tar"
        roster=source_asset(self.a.root,bundle)
        cmd=f"cd {shlex.quote(self.remote)} && OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python -u study/train_intention.py ."
        with bundle.open("rb")as f,(out/"train.log").open("ab",buffering=0)as log:
            subprocess.run(self.ssh+[self.dst,cmd],stdin=f,stdout=log,stderr=log,check=True)
        for f in ("option11.pt","option11.json"):self.download("option/"+f,models/f)
        receipt=json.loads((models/"option11.json").read_text())
        assert receipt["weights"]==sha(models/"option11.pt")and receipt["success_suffixes"]==len(roster)
        lock=dict(checkpoint=receipt["weights"],receipt=sha(models/"option11.json"),source_roster=sha(bundle.with_suffix(".json")),
            teaching_packet=sha(bundle),protocol=sha(out/"protocol.json"))
        (models/"weights_lock.json").write_text(json.dumps(lock,indent=2)+"\n")
    def gate(self):
        out=self.a.root/"intent";work=out/"gates"
        if (work/"weights_lock.json").exists():return
        gate_inputs(self.a.root)
        self.execute("mkdir -p "+shlex.quote(self.remote+"/option/gates"))
        for f in ("source_features.npz","source_manifest.json"):self.upload(work/f,self.remote+"/option/gates/"+f)
        cmd=f"cd {shlex.quote(self.remote)} && PYTHONPATH=gates OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python -u study/fit_option_gate.py option/gates"
        self.execute(cmd)
        for f in ("gates.pt","gate_audit.json"):self.download("option/gates/"+f,work/f)
        audit=json.loads((work/"gate_audit.json").read_text())
        assert audit["model_sha"]==sha(work/"gates.pt") and audit["source_features"]==sha(work/"source_features.npz")
        lock=dict(weights=sha(work/"gates.pt"),source=sha(work/"source_manifest.json"),source_features=sha(work/"source_features.npz"),
                  actor=sha(out/"models/option11.pt"),protocol=sha(out/"protocol.json"),audit=sha(work/"gate_audit.json"))
        (work/"weights_lock.json").write_text(json.dumps(lock,indent=2)+"\n")
    def all(self):
        out=self.a.root/"intent"
        for f in ("intention.py","train_intention.py","option_rollout.py","fit_option_gate.py","live.py","design.py","stream.py"):
            self.upload(HERE/f,self.remote+"/study/"+f)
        self.execute("mkdir -p "+shlex.quote(self.remote+"/gates"))
        for f in ("gate.py","stream_clock.py"):self.upload(self.a.gate_code/f,self.remote+"/gates/"+f)
        self.upload(out/"protocol.json",self.remote+"/intent_protocol.json")
        self.train()
        wait_for(lambda:len(list((self.a.root/"test/sealed").glob("*.npz")))==450,self.a.end,"all 750 primary rollouts before new native calibration")
        if len(list((out/"calibration/late_active").glob("*.npz")))!=60:
            self.track(["python","-u","study/option_rollout.py","calibration","--adapter","option/option11.pt","--width",str(self.a.width),
                        "--modes","carry","early_active","late_active"])
        self.gate()
        common=all_inputs(self.a.root);self.upload(common,self.remote+"/option/common_inputs.npz")
        for modes,n in ((["early_active","late_active"],90),(["signed","direct"],90),(["early_neutral","late_neutral"],18)):
            if all(len(list((out/"test"/m).glob("*.npz")))==n for m in modes):continue
            opt=["--neutral-subset"]if n==18 else []
            self.track(["python","-u","study/option_rollout.py","test","--adapter","option/option11.pt","--gates","option/gates/gates.pt",
                        "--common","option/common_inputs.npz","--width",str(self.a.width),"--modes",*modes,*opt])

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("--host",required=True);p.add_argument("--port",type=int,required=True)
    p.add_argument("--identity",type=Path,required=True);p.add_argument("--camera",required=True);p.add_argument("--remote",required=True)
    p.add_argument("--gate-code",type=Path,required=True);p.add_argument("--width",type=int,default=7);p.add_argument("--end",type=float,required=True)
    a=p.parse_args();a.model=a.root/"intent";OptionWorkflow(a).all()
