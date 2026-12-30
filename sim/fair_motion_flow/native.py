"""Run each flow action expert on actual LIBERO physics, using immutable held-out schedules."""
import argparse
from collections import deque
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from model import Expert,H,L,MIN_AGE,words
from sim_client import Sim

ROOT=Path("/workspace/fair_flow")

def sha(path):
    with path.open("rb") as stream:return hashlib.file_digest(stream,"sha256").hexdigest()


def signature(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def innovation(case,tick,device):
    key=f"flow-8071/{case['suite']}/{case['task']}/{case['init']}/{tick}"
    seed=int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],"little")
    gen=torch.Generator(device=device).manual_seed(seed)
    return torch.randn((1,H,7),generator=gen,device=device)


def pixels(image):
    return np.asarray(Image.fromarray(image).resize((64,64),Image.Resampling.BICUBIC))


@torch.inference_mode()
def execute(model,env,case,rule,intervals,noise_fn=innovation,calendar=None):
    device=next(model.parameters()).device
    obs=env.fresh_reset(case["suite"],case["task"],case["init"])
    instruction,horizon=obs["task"],obs["max_steps"]
    initial=[env.fingerprint(),*(signature(obs[k]) for k in ("img","wrist","state"))]
    if case["dy"]:
        env._send(dict(cmd="set_shift",dy=case["dy"]));assert env._recv()
    text=torch.tensor([words(instruction)],device=device)
    history=deque(maxlen=2*L-1)
    prev=np.zeros(7,np.float32);active=None
    starts=[];states=[];plans=[];actions=[];scores=[];front=[];wrist=[];frames=[];q=[];signals=[];latencies=[]
    for tick in range(horizon+1):
        if tick%6==0 or obs.get("done") or tick==horizon:
            front.append(obs["img"][::4,::4].copy());wrist.append(obs["wrist"][::4,::4].copy());frames.append(tick)
        signals.append([signature(obs[k]) for k in ("img","wrist","state")])
        q.append(obs["state"])
        if obs.get("done") or tick==horizon:break
        images=torch.from_numpy(np.stack([pixels(obs[k]) for k in ("img","wrist")])).to(device)
        with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=="cuda"):
            spatial=model.vision(images)
            history.append((spatial,torch.as_tensor(obs["state"],device=device),torch.as_tensor(prev,device=device)))
            items=[history[0]]*(2*L-1-len(history))+list(history)
            img,pos,previous=(torch.stack(x)[None] for x in zip(*items[::2]))
            h=model.history(img,pos,previous,text)
            states.append(h[0,-1].float().cpu().numpy())
            age=0 if active is None else tick-starts[-1]
            score=np.nan
            if active is None:
                call=True
            else:
                if age>=MIN_AGE and age<H and model.mode!="fixed":
                    score=float(model.score(h,active,torch.tensor([age],device=device),launch_state))
                if calendar is not None and tick < len(calendar):call=bool(calendar[tick])
                elif rule=="at10" or model.mode=="fixed":call=age==10
                elif rule=="donor":call=age==intervals[(len(starts)-1)%len(intervals)]
                else:call=age>=H or (age>=MIN_AGE and score>float(model.threshold))
            scores.append(score)
            if call:
                before=time.monotonic()
                noise=noise_fn(case,tick,device)
                launch_state=h[:,-1].clone()
                active=model.physical(model.forecast(launch_state,noise,4))
                p=active[0].float().cpu().numpy()
                latencies.append(time.monotonic()-before)
                assert p.shape==(H,7) and np.isfinite(p).all()
                starts.append(tick);plans.append(p)
            prev=plans[-1][tick-starts[-1]]
        obs=env.step(prev);actions.append(prev)
    movement=None
    if case["dy"]:
        env._send(dict(cmd="shift_receipt"));movement=env._recv()
        if len(actions)>=23:
            assert movement is not None and np.isclose(movement["immediately_after"][1]-movement["before"][1],case["dy"])
    return dict(case=json.dumps(case),mode=model.mode,rule=rule,initial=initial,instruction=instruction,
                success=bool(obs.get("done")),steps=len(actions),start=starts,plans=plans,a=actions,q=q,
                latent=np.asarray(states,dtype=np.float16),signatures=signals,scores=scores,frames=frames,front=front,wrist=wrist,
                latencies=latencies,movement=json.dumps(movement),donor_intervals=intervals or [])


def run(lane,lanes,until,seed,scope,model_type=Expert,port_base=28710,noise_fn=innovation):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    protocol=json.loads((ROOT/"native_protocol.json").read_text())
    panels=("final","stress") if scope=="full" else ("final",)
    out=ROOT/"native"/f"step{until}_seed{seed}";out.mkdir(exist_ok=True,parents=True)
    models={};hashes={}
    for mode in ("fixed","direct","turn"):
        p=ROOT/"runs"/f"{mode}_{seed}"/f"step{until}.pt"
        while not p.with_suffix(".json").is_file():time.sleep(7)
        ck=torch.load(p,weights_only=True,map_location="cpu")
        model=model_type(mode).cuda();model.load_state_dict(ck["weights"]);models[mode]=model.eval()
        hashes[mode]=sha(p)
    for panel in panels:
        cases=protocol[panel]["cases"]
        if scope=="balanced":cases=[c for c in cases if c["task"] in (0,4)]
        # Both layout partners for a task and sign sit on one lane; no cross-lane race for donor creation.
        keys=list(dict.fromkeys((c["suite"],c["task"],c["disturbance"]) for c in cases))
        active=set(keys[lane::lanes])
        selected=[c for c in cases if (c["suite"],c["task"],c["disturbance"]) in active]
        if not selected:continue
        server=ROOT/("stress_server.py" if panel=="stress" else "sim_server.py")
        env=Sim(port_base+lane,venv="/opt/aktok_recovery_sim/venv/bin/python",server=str(server),log=str(out/f"env{lane}.log"))
        try:
            for rule,modes in (("live",models),("at10",("turn",)),("donor",("turn","direct"))):
                if scope=="nominal_live" and rule!="live":continue
                for c in selected:
                    for mode in modes:
                        path=out/f"{c['id']}_{mode}_{rule}.npz"
                        if path.is_file():continue
                        intervals=None;donor=""
                        if rule=="donor":
                            dp=out/f"{c['donor']}_{mode}_live.npz"
                            with np.load(dp) as d:intervals=np.diff(d["start"]).astype(int).tolist()
                            if not intervals:
                                # Record unavailability explicitly. A terminal partial cannot identify a complete duration.
                                (out/(path.stem+".unavailable")).write_text(c["donor"]);continue
                            assert min(intervals)>=MIN_AGE and max(intervals)<=H
                            donor=sha(dp)
                        result=execute(models[mode],env,c,rule,intervals,noise_fn)
                        with path.with_suffix(".part").open("wb") as dst:
                            np.savez_compressed(dst,**result,model_sha=hashes[mode],donor_sha=donor)
                        path.with_suffix(".part").replace(path)
                        print("saved",path.name,flush=True)
        finally:env.close()
    (out/f"lane{lane}_{scope}.done").touch()


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("lane",type=int);p.add_argument("lanes",type=int)
    p.add_argument("until",type=int);p.add_argument("seed",type=int);p.add_argument("scope",choices=("full","nominal","balanced"))
    a=p.parse_args();os.environ["BASE_SIM_SERVER"]=str(ROOT/"sim_server.py")
    run(a.lane,a.lanes,a.until,a.seed,a.scope)

