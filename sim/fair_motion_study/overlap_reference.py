"""Test consistent overlapping samples while keeping the released policy and its inputs fixed."""
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
from openpi_client import image_tools

REF=Path("/workspace/fair_reference");ROOT=Path("/workspace/fair_overlap_ref")
sys.path.insert(0,str(REF));sys.path.insert(0,"/workspace/fair_teacher")
from flow import load_policy
from reference import execute,seed
from sim_client import Sim


class Sampler:
    def __init__(self,policy,c,draw,interval):
        self.p=policy;self.case=c;self.draw=draw;self.interval=interval;self.t=0

    def noise(self,t):
        offset=t%10;block=t-offset
        def chunk(k):
            return np.random.default_rng(seed(self.case,self.draw,k)).standard_normal((10,32),dtype=np.float32)
        a=chunk(block)
        return np.concatenate((a[offset:],chunk(block+10)[:offset])) if offset else a

    def send(self,row):
        assert row["seed"]==seed(self.case,self.draw,self.t)
        noise=self.noise(self.t)
        if self.t%10==0:
            assert np.array_equal(noise,np.random.default_rng(row["seed"]).standard_normal((10,32),dtype=np.float32))
        assert np.array_equal(noise[1:],self.noise(self.t+1)[:-1])
        def im(x):return image_tools.convert_to_uint8(image_tools.resize_with_pad(x,224,224))
        args={"observation/image":im(row["img"]),"observation/wrist_image":im(row["wrist"]),
              "observation/state":row["state"],"prompt":row["task"]}
        self.result=np.asarray(self.p.infer(args,noise=noise)["actions"],dtype=np.float32);self.t+=self.interval

    def recv(self):return self.result


def main():
    model=load_policy();cases=json.loads((REF/"protocol.json").read_text())
    out=ROOT/"trials";out.mkdir(exist_ok=True)
    for split in ("final","stress"):
        server=REF/("sim_server.py" if split=="final" else "stress_server.py")
        os.environ["BASE_SIM_SERVER"]=str(REF/"sim_server.py")
        env=Sim(29465,venv="/opt/aktok_recovery_sim/venv/bin/python",server=str(server),log=str(ROOT/"physics.log"))
        try:
            for c in cases[split]["cases"]:
                for interval in (8,10):
                    target=out/f"{c['id']}_fixed{interval}_draw11.npz"
                    if not target.exists():execute(env,Sampler(model,c,11,interval),c,interval,11,target)
        finally:env.close()
    result={}
    for split in ("final","stress"):
        for interval in (8,10):
            r=dict(n=0,same_goal=0,goals=0,old_goals=0,only_new=0,only_old=0,all_actions_equal=0,
                   whole_signature_equal=0,same_first_noise_and_action=0,steps=0,calls=0)
            for c in cases[split]["cases"]:
                file=f"{c['id']}_fixed{interval}_draw11.npz"
                with np.load(out/file) as new,np.load(REF/"trials"/file) as old:
                    n=len(new["action"]);go=int(new["success"]);prior=int(old["success"])
                    assert np.array_equal(new["initial"],old["initial"])
                    assert np.array_equal(new["action"],new["plans"][np.arange(n)//interval,np.arange(n)%interval])
                    r["goals"]+=go;r["old_goals"]+=prior;r["n"]+=1;r["same_goal"]+=int(go==prior)
                    r["only_new"]+=int(go>prior);r["only_old"]+=int(go<prior);r["steps"]+=n;r["calls"]+=len(new["starts"])
                    r["all_actions_equal"]+=int(np.array_equal(new["action"],old["action"]))
                    r["whole_signature_equal"]+=int(np.array_equal(new["signatures"],old["signatures"]))
                    r["same_first_noise_and_action"]+=int(np.array_equal(new["action"][:interval],old["action"][:interval]))
            result[split+"/fixed"+str(interval)]=r
    (ROOT/"paired.json").write_text(json.dumps(result,indent=2)+"\n")
    with (ROOT/"checksums.tmp").open("w") as f:
        for p in sorted(out.glob("*.npz")):
            f.write(hashlib.sha256(p.read_bytes()).hexdigest()+"  trials/"+p.name+"\n")
    (ROOT/"checksums.tmp").replace(ROOT/"checksums.sha256");(ROOT/"complete").touch()


if __name__=="__main__":main()

