"""Use the unchanged four reference policies in sham and symmetrically displaced physical environments."""
import json,sys,time
from pathlib import Path
import numpy as np
import torch
S=Path("/tmp/continuity_shift")
B=Path("/tmp/continuity_reference")
sys.path.insert(0,str(B/"code"))
import native as study

class ShiftSim(study.Sim):
    def _send(self,m):
        if m["cmd"]=="reset":m=dict(m,layout=self.layout)
        return super()._send(m)

def main():
    torch.set_num_threads(1);torch.set_float32_matmul_precision("highest")
    proto=json.loads((S/"protocol.json").read_text());cal=json.loads((S/"calibration.json").read_text())["cases"]
    base_lock=json.loads((B/"native_lock.json").read_text())
    for key,h in base_lock.items():assert study.sha(Path(key))==h
    paths=[S/"protocol.json",S/"calibration.json",B/"native_lock.json",*[S/"code"/s for s in ("run.py","server.py","physics.py","calibrate.py")]]
    src={str(key):study.sha(key) for key in paths};dst=S/"native_lock.json"
    if dst.exists():assert json.loads(dst.read_text())==src
    else:study.write_json(dst,src)
    lock=study.sha(dst);flip=json.loads((B/"validation.json").read_text())["flip"]
    cohort=[c for c in proto["cases"] if cal[c["suite"]+"_"+str(c["task"])]]
    assert cohort
    n=len(cohort)*len(proto["layouts"])*len(proto["variants"]);(S/"expected.txt").write_text(str(n)+"\n")
    actor=study.Actor().cuda().eval();actor.load_state_dict(torch.load(study.G/"input/predictive_11.pt",weights_only=True))
    asset=study.AnchorAssets();vis=study.image();proj=study.VisualStream(None,study.BASE/"inputs/projections.npz","cuda");txt=study.words()
    s=ShiftSim(port=22518,server=str(S/"code/server.py"),log=str(S/"logs/sim.log"));ini=proto["fresh_init"]
    try:
        for c in cohort:
            tag=c["suite"]+"_"+str(c["task"]);ref=study.archive_policy_source(B/"refs"/(tag+".npz"));goal=txt[asset.task_id(c["instruction"])][None]
            for name in proto["layouts"]:
                s.layout=name;study.R=S/"scratch"/name
                for k in ("receipts","outbox"):(study.R/k).mkdir(exist_ok=True,parents=True)
                for m in proto["variants"]:
                    key=tag+"_"+str(ini)+"_"+m;name2=key+"_"+name
                    final=S/"outbox"/(name2+".npz");receipt=S/"receipts"/(name2+".json")
                    if receipt.exists():continue
                    study.trial(s,asset,vis,proj,actor,goal,c,ini,m,ref,flip,lock)
                    rr=json.loads((study.R/"receipts"/(key+".json")).read_text())
                    (study.R/"outbox"/(key+".npz")).replace(final);rr["file"]=final.name;study.write_json(receipt,rr)
                    print(name2,flush=True)
    finally:s.close()
    assert len(list((S/"receipts").glob("*.json")))==n
    (S/"COMPLETE").write_text(str(time.time()))

if __name__=="__main__":main()
