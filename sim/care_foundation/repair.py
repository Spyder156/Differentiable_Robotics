"""Re-enroll only reset-hash mismatches, before executing any replacement action."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from common import Motor,array_sha
from observer import Observer
from rollout import ROOT,run_case
from sim_client import Sim
import stock_reference


class PairedStart:
    def __init__(self,env,expected):
        self.env=env;self.expected=expected;self.failures=[]
    def fresh_reset(self,*args):
        for _ in range(12):
            obs=self.env.fresh_reset(*args)
            sig=[self.env.fingerprint(),*(array_sha(obs[k]) for k in ("img","wrist","state"))]
            if sig==self.expected:return obs
            self.failures.append([i for i,(a,b) in enumerate(zip(sig,self.expected)) if a!=b])
        raise RuntimeError(f"Could not reproduce the enrolled initial state: {self.failures}")
    def __getattr__(self,name):return getattr(self.env,name)


def main():
    parser=argparse.ArgumentParser();parser.add_argument("split");parser.add_argument("arms",nargs="+")
    parser.add_argument("--allocation",action="store_true")
    args=parser.parse_args();split=args.split
    if split=="noise":
        from allocation import PROTOCOL
        PROTOCOL["draw"]=230
    root=ROOT/("allocation" if args.allocation else "outputs")/split
    anchor=(ROOT/"outputs"/split/"fixed5") if args.allocation and split=="confirmation" else (root/("fixed5" if args.allocation else "fixed"))
    sources=sorted(anchor.glob("*.npz"))
    if not sources:raise RuntimeError("Missing fixed observations")
    mismatches=[]
    for p in sources:
        with np.load(p) as z:expected=z["initial"].tolist()
        for arm in args.arms:
            f=root/arm/p.name
            with np.load(f) as z:
                initial=z["initial"].tolist()
            if initial!=expected:mismatches.append((arm,p.name,expected,initial))
    print("reset mismatches",[(r[0],r[1]) for r in mismatches],flush=True)
    if not mismatches:return
    torch.set_num_threads(1);motor=Motor()
    ck=torch.load(ROOT/"turn.pt",map_location="cpu",weights_only=False)
    net=Observer(ck["vision_dim"],ck["text_dim"],"turn");net.load_state_dict(ck["state"]);net.eval()
    sel=json.loads((ROOT/"selection.json").read_text())["selected"]
    env=Sim(28739,venv="/opt/aktok_recovery_sim/venv/bin/python",server=str(ROOT/"sim_server.py"),log=str(ROOT/"repair_env.log"))
    receipts=[]
    try:
        for arm,name,expected,original in mismatches:
            p=root/arm/name;dest=ROOT/"reset_mismatches"/("allocation" if args.allocation else "pace")/split/arm/name;dest.parent.mkdir(parents=True,exist_ok=True)
            paired=PairedStart(env,expected)
            if dest.exists():raise RuntimeError(f"Already archived unmatched original {dest}")
            p.rename(dest)
            suite,tid,layout=Path(name).stem.split("_");tid=int(tid[1:]);layout=int(layout[1:])
            try:
                if args.allocation:
                    from allocation import trace
                    packet=None;cut=0
                    if arm in ("turn","state"):
                        cut=json.loads((ROOT/"allocation"/"selection.json").read_text())[arm]
                        with np.load(ROOT/"allocation"/(arm+".npz")) as z:packet=dict(z)
                    trace(paired,motor,net,split,arm,layout,suite,tid,packet,cut)
                elif arm=="fixed5":
                    stock_reference.run(paired,motor,json.loads((ROOT/"protocol.json").read_text()),suite,tid,layout,split)
                else:
                    model=None;spec=sel
                    if arm=="motor_context":spec=json.loads((ROOT/"context_selection.json").read_text())[0][1]
                    if arm in ("learned","motor_context"):
                        with np.load(ROOT/(spec["model"]+".npz")) as z:model=dict(z)
                    run_case(paired,motor,net,(suite,tid,layout),arm,split,model,spec["threshold"],spec["rate"])
                with np.load(p) as z:assert z["initial"].tolist()==expected
            except BaseException:
                if not p.exists():dest.rename(p)
                raise
            receipts.append(dict(arm=arm,case=name,original=original,expected=expected,pre_action_rejections=paired.failures))
    finally:env.close()
    path=(ROOT/"allocation" if args.allocation else ROOT)/(split+"_reset_repairs.jsonl")
    with path.open("a") as f:
        for r in receipts:f.write(json.dumps(r)+"\n")


if __name__=="__main__":main()
