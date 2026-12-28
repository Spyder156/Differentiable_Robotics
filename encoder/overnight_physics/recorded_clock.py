"""Match historical demonstration tensors to their recorded 10 Hz clock while retaining true 20 Hz native time."""
import argparse,copy,json,shutil
from pathlib import Path
import numpy as np
import torch
import native
import fit as original_fit
import demo_audit,fork_audit
from data import Dataset
from servo_head import main as fit_heads
from streams import write,wait,digest
ARMS=("original","attention_physical","displacement","observer")
SEEDS=(11,22,33)
class RecordedDataset(Dataset):
    def batch(self,e,t):
        w=super().batch(e,t);w["sec"]*=2;w["fdt"]*=2;return w

def paths(root):
    alias=root/"recorded_clock";out=root/"results/recorded_clock";out.mkdir(exist_ok=True)
    alias.mkdir(exist_ok=True)
    for k in ("source","core","code","forks","optical"):
        if not (alias/k).is_symlink():(alias/k).symlink_to(root/k)
    if not (alias/"results").is_symlink():(alias/"results").symlink_to(out)
    p=out/"servo";p.mkdir(exist_ok=True)
    return alias,out
def register(root):
    alias,out=paths(root);wait(root/"core/clock_provenance.json");spec=json.loads((root/"core/clock_provenance.json").read_text());assert spec["fps"]==10 and len(spec["files"])==100
    p=out/"protocol.json";record=dict(when="Correction registered after first temporal fits and most first physical runs, before recorded-time weights or these matched native starts were seen.",source="Earlier fit used archive index/20; source metadata and actual all 100 locally available sample timestamps indicate 10Hz. The exported timebase is measured, original motor dwell remains unverified. New native controls remain 20 Hz. Correct duration to all encoder, prediction and subdivision heads for source demos, preserve native forks and every other optimizer/sample rule.",archive_sha=digest(root/"core/clock_provenance.json"),arms=list(ARMS),seeds=list(SEEDS),updates=original_fit.STEPS,original=digest(root/"results/source_lock.json"))
    if p.exists():assert json.loads(p.read_text())==record
    else:write(p,record)
    shutil.copyfile(root/"core/clock_provenance.json",out/"timestamps.json")
    parent=json.loads((root/"results/servo/protocol.json").read_text());rows=[]
    for i,c in enumerate([r for r in parent["cases"] if r["init"]==16]):
        d=copy.deepcopy(c);d["key"]=d["key"].replace("_i16","_i45");d["init"]=45
        d["goals"]=[d["goals"][i%2]];rows.append(d)
    arms=[mode+"_"+arm for mode in ("nominal","recorded") for arm in ("original","attention_physical","displacement","observer")]+["hold","replay"]
    parent.update(cases=rows,test_arms=arms,scope="Matched fresh 24-instruction physical deployment at init45. One goal per instruction, alternating planar and approach/closure, four decisions per goal. Physical clock 20Hz throughout. Eight seed11 cameras differ only by historical source recorded time convention or named architecture. All source readouts separately calibrated on the same 192+60 20Hz physical endpoint source/calibration pool. Hold and exact reachable reference included.")
    target=out/"servo/protocol.json"
    if target.exists():assert json.loads(target.read_text())==parent
    else:write(target,parent)
def train(root):
    alias,out=paths(root);wait(out/"protocol.json");ds=RecordedDataset(alias);primary=json.loads((root/"results/source_lock.json").read_text());p=out/"source_lock.json"
    updated=dict(primary,source=primary["original"],corrected_roster_hash=digest(root/"results/source_lock.json"),corrected_protocol=digest(out/"protocol.json"),training_code=digest(Path(__file__)),methods=list(ARMS),seeds=list(SEEDS))
    if p.exists():assert json.loads(p.read_text())==updated
    else:write(p,updated)
    for seed in SEEDS:
        for arm in ARMS:original_fit.fit(alias,ds,seed,arm,original_fit.STEPS,digest(p))
        write(out/f"seed_{seed}_lock.json",{a:digest(out/"models"/f"{a}_{seed}.pt") for a in ARMS})
    write(out/"fit_lock.json",{str(s):digest(out/f"seed_{s}_lock.json") for s in SEEDS})
def native_paths(root):
    alias,out=paths(root);tmp=root/"recorded_deploy";tmp.mkdir(exist_ok=True);(tmp/"results").mkdir(exist_ok=True)
    for p,t in ((tmp/"code",root/"code"),(tmp/"source",root/"source"),(tmp/"core",root/"core"),(tmp/"sim.ready",root/"sim.ready"),(tmp/"results/servo",out/"servo")):
        if not p.is_symlink():p.symlink_to(t)
    return tmp
Base=native.Controller
class Comparison(Base):
    def __init__(self,tmp,name,seed,reader):
        epoch,arm=name.split("_",1);root=tmp.parent;alias,_=paths(root);scope=root if epoch=="nominal" else alias
        super().__init__(scope,arm,seed,reader)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("mode",choices=["register","train","calibrate","audit","capture","deploy"]);p.add_argument("--part",type=int,default=0);p.add_argument("--total",type=int,default=2);a=p.parse_args();torch.set_num_threads(1)
    alias,out=paths(a.root)
    if a.mode=="register":register(a.root)
    elif a.mode=="train":train(a.root)
    elif a.mode=="calibrate":fit_heads(alias,11)
    elif a.mode=="audit":
        wait(out/"fit_lock.json");fork_audit.run(alias);demo_audit.Dataset=RecordedDataset;demo_audit.run(alias)
    else:
        tmp=native_paths(a.root);native.Controller=Comparison;a.root=tmp;a.port=(22864 if a.mode=="capture" else 22874)+a.part;a.only="";a.seed=11;native.main(a)
