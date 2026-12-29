"""A source-physically matched eight-control reflex, then the ordinary ACT motor under the same query budget."""
import argparse
import json
from pathlib import Path
import numpy as np
from supervise import Runner,sha,wait_for

def register(root):
    prior=json.loads((root/"controls_protocol.json").read_text())
    spec=dict(ids=prior["stale_cases"],stage="late",controls=8,command=[0,0,.85,0,0,0,-1],
              rule="One normal current-history ACT query at the late opportunity and ordinary 10-tick queries afterward, exactly as for the learned option. Override only the eight applied commands starting at the opportunity. At age 8 resume the ACT command at the correct cursor in the plan formed at age 5. No reference or target geometry.",
              source="The first eight commands in the supplied source reference controller are identical across tasks, images and outcomes.",
              comparison=["late_reflex","late_active","late_refresh","carry"],primary_protocol=sha(root/"protocol.json"),option_weights=sha(root/"intent/models/option11.pt"))
    out=root/"intent/reflex_protocol.json";out.write_text(json.dumps(spec,indent=2)+"\n")

def score(root):
    ids=json.loads((root/"intent/reflex_protocol.json").read_text())["ids"];assert len(ids)==45
    d={}
    for rid in ids:
        cases={}
        for k in ("late_reflex","late_active","late_refresh","carry"):
            p=root/"intent/test"/k/(rid+".npz")if k in("late_reflex","late_active")else root/"test/sealed"/(rid+"_"+k+".npz")
            with np.load(p)as f:
                fork=int(f["fork"]);target=int(f["truth_target"]);g=f["truth_grasp"][:,target]
                cases[k]=dict(success=int(f["success"]),lift25=int((g&(f["truth_rise"][:,target]>.025)).any()),
                              steps=int(f["steps"]),queries=len(f["launch"]),initial=str(f["initial"]),fork=fork)
                if k=="late_reflex" and fork>=0:
                    cmd=np.array([0,0,.85,0,0,0,-1],"f");seq=f["a"][fork:fork+8]
                    assert np.array_equal(seq,np.repeat(cmd[None],len(seq),axis=0))
                    regular=np.arange(0,len(f["a"]),10)
                    assert np.array_equal(f["launch"],np.sort(np.r_[regular,fork]))
        assert len(set(v["initial"]for v in cases.values()))==1
        d[rid]=cases
    out=root/"intent/reflex_results.json";out.write_text(json.dumps(dict(rows=d,summary={k:sum(case[k]["success"]for case in d.values())for k in next(iter(d.values()))}),indent=2)+"\n")

def run(a):
    a.model=a.root/"intent";r=Runner(a);root=a.root
    wait_for(lambda:all(len(list((root/"intent/test"/k).glob("*.npz")))==n for k,n in (("early_active",90),("signed",90),("direct",90),("late_neutral",18))),a.end,"verified core persistent-option deployments")
    r.upload(root/"intent/reflex_protocol.json",r.remote+"/option/reflex_protocol.json")
    r.upload(Path(__file__).with_name("option_rollout.py"),r.remote+"/study/option_rollout.py")
    r.track(["python","-u","study/option_rollout.py","test","--adapter","option/option11.pt","--common","option/common_inputs.npz",
             "--width",str(a.width),"--modes","late_reflex","--reflex-subset"])
    score(root)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["register","run","score"]);p.add_argument("root",type=Path)
    p.add_argument("--host");p.add_argument("--port",type=int);p.add_argument("--identity",type=Path);p.add_argument("--camera");p.add_argument("--remote");p.add_argument("--gate-code",type=Path)
    p.add_argument("--width",type=int,default=7);p.add_argument("--end",type=float)
    a=p.parse_args()
    if a.mode=="register":register(a.root)
    elif a.mode=="score":score(a.root)
    else:run(a)
