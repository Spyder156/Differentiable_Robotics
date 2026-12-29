"""Publish science only after the source weights and original prospective choices are sealed."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import shlex
import subprocess
import sys
import time
from supervise import HERE,Runner,sha,wait_for

def script(name,*args):
    subprocess.run([sys.executable,str(HERE/name),*map(str,args)],check=True,env=dict(os.environ,OPENBLAS_NUM_THREADS="2",OMP_NUM_THREADS="2"))

def copy_report(root):
    source=root/"intent/presentation";out=root.parent/"reader/persistent-option"
    shutil.copytree(source,out,dirs_exist_ok=True)
    expected={str(p.relative_to(source)):sha(p) for p in source.rglob("*") if p.is_file()}
    actual={name:sha(out/name) for name in expected}
    assert expected==actual
    proof=dict(files=len(actual),bytes=sum((out/name).stat().st_size for name in actual),
               unique_native_starts=90,core_native_arms=9,generic_reset_starts=45,
               page=actual["index.html"],score_table=actual["scores.json"],
               paired_motion_atlases=sum(name.startswith("motion/") for name in actual))
    if (source/"geometry/receipt.json").is_file():
        proof["embedding_decision_verification"]=actual["geometry/receipt.json"]
    (root/"intent/reader_mirror_verified.json").write_text(json.dumps(proof,indent=2)+"\n")
    return actual

class Finalize(Runner):
    def teacher(self):
        out=self.a.root/"intent";dest=out/"teacher_forced.json"
        if dest.exists():return
        packet=out/"test_teacher_inputs.tar"
        script("teacher_forcing.py","pack",self.a.root,packet)
        self.upload(HERE/"teacher_forcing.py",self.remote+"/study/teacher_forcing.py")
        cmd=f"cd {shlex.quote(self.remote)} && OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python -u study/teacher_forcing.py evaluate ."
        temp=dest.with_suffix(".part")
        with packet.open("rb")as f,temp.open("wb")as result,(out/"teacher_forced.log").open("ab")as log:
            subprocess.run(self.ssh+[self.dst,cmd],stdin=f,stdout=result,stderr=log,check=True)
        d=json.loads(temp.read_text());assert len(d["rows"])==180;temp.replace(dest)
    def all(self):
        root=self.a.root;end=self.a.end;model=self.a.model/"gates";out=root/"intent"
        wait_for(lambda:(model/"test_features.npz").exists(),end,"90 blind ACT source-basis trajectories")
        script("geometry_view.py",root,model,self.a.gate_code,root.parent/"reader/turns-test","--split","test")
        wait_for(lambda:(model/"decision_lock.json").exists(),end,"original 90 target choices")
        lock=json.loads((model/"decision_lock.json").read_text())
        assert sha(model/"test_decisions.json")==lock["decisions_sha256"]
        wait_for(lambda:(root/"primary_receipt.json").exists(),end,"primary native integrity")
        script("contact_timing.py",root,"test")
        wait_for(lambda:(out/"gates/weights_lock.json").exists(),end,"persistent option calibration and freeze")
        self.teacher()
        wait_for(lambda:all(len(list((out/"test"/k).glob("*.npz")))==90 for k in ("early_active","late_active","signed","direct")),end,"all 360 principal persistent-intention native futures")
        script("motor_drift.py",root);script("option_chance.py","score",root);script("reacquisition.py",root,"test");script("intent_report.py",root)
        index=copy_report(root);(out/"presentation_receipt.json").write_text(json.dumps(index,indent=2)+"\n")
        wait_for(lambda:(out/"reflex_results.json").exists(),end,"45 matched eight-command generic reset controls")
        script("intent_report.py",root);index=copy_report(root)
        (out/"presentation_receipt.json").write_text(json.dumps(index,indent=2)+"\n")
        wait_for(lambda:all(len(list((root/"test/live"/f"{m}_{s}_fixed").glob("*.npz")))==90 for m in ("ordinary","corrected")for s in (11,22,33)),end,"six complete fixed ACT deployments")
        wait_for(lambda:len(list((root/"test/stale").glob("*.npz")))==90,end,"matched older-plan phase restarts")
        script("audit_deployments.py",root)
        code=root/"portable_source";code.mkdir(exist_ok=True)
        for f in HERE.iterdir():
            if f.is_file()and f.suffix in (".py",".html",".md",".dot"):shutil.copy2(f,code/f.name)
        v=json.loads((root/"deployments_verified.json").read_text())
        record=dict(primary_futures=750,independent_live_sentinels=2,additional_verified_rollouts=v['completed'],native_rollouts=752+v['completed'],
              primary=sha(root/"primary_receipt.json"),deployments=sha(root/"deployments_verified.json"),baseline_decisions=sha(model/"decision_lock.json"),
              option_weights=sha(out/"models/weights_lock.json"),option_gates=sha(out/"gates/weights_lock.json"),paper=sha(out/"presentation_receipt.json"),
              source_timing=sha(root/"source_timing_audit.json"),test_timing=sha(root/"test_timing_audit.json"),
              offline_option=sha(out/"teacher_forced.json"),generic_reflex=sha(out/"reflex_results.json"),
              software={f.name:sha(f)for f in code.iterdir()if f.is_file()})
        (root/"final_receipt.json").write_text(json.dumps(record,indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("model",type=Path);p.add_argument("--host",required=True);p.add_argument("--port",required=True,type=int)
    p.add_argument("--identity",type=Path,required=True);p.add_argument("--remote",required=True);p.add_argument("--camera",required=True);p.add_argument("--gate-code",type=Path,required=True);p.add_argument("--end",type=float,required=True)
    Finalize(p.parse_args()).all()
