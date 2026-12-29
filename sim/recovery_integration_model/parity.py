"""Audit the gate's streaming/offline token and held-plan inputs on a real source tape."""
import io
import json
from pathlib import Path
import sys

import numpy as np
import torch

from collect_features import one
from motor import load_actor
from stream_clock import LiveClock


@torch.inference_mode()
def check(root):
    torch.set_num_threads(2)
    torch.backends.mha.set_fastpath_enabled(False)
    root=Path(root)
    actor=load_actor(root/"inputs/bidi_11.pt").eval()
    with np.load(io.BytesIO(sys.stdin.buffer.read()))as file:
        keys=("z","q","prev","ticks","launch","proposal","early","late","id","task_index")
        tape={k:file[k]for k in keys}
    with np.load(root/"inputs/text_clip.npz")as f:
        lang=(f["tokens"]*f["mask"][...,None]).sum(1)/f["mask"].sum(1)[:,None]
    lang=torch.as_tensor(lang[int(tape["task_index"])],device="cuda",dtype=torch.float32)
    offline=one(actor,lang,tape)
    clock=LiveClock([],actor,lang);held=None;last=None
    results=[];action_errors=[];gripper_mismatches=0
    launches=tape["launch"].tolist();at={int(tape[k]):i for i,k in enumerate(("early","late"))}
    for t,(z,q,p)in enumerate(zip(tape["z"],tape["q"],tape["prev"])):
        clock.observe(z,q,p,t,held,last)
        if t in at:
            i=at[t];h,queue,ages,_=clock.raw()
            delta=float(np.abs(h[0].numpy()-offline["emission"][i]).max())
            assert delta<1e-6 and np.array_equal(queue[0],offline["queue"][i]) and np.array_equal(ages[0],offline["age"][i])
            results.append(dict(tick=t,feature_max_error=delta,prior_age=int(ages[0,-1]),committed_slots=int(queue[0,-1,:,8].sum())))
        if t in launches:
            ix=np.maximum(0,np.arange(t-11,t+1))
            args=[torch.as_tensor(tape[k][ix],device="cuda")[None]for k in ("z","q","prev","ticks")]
            with torch.autocast("cuda",dtype=torch.bfloat16):
                memory=actor.mix(*[a.float()for a in args[:3]],args[3].long(),lang[None])
                commands=actor.native(actor.plan(memory)[0].float())[0].cpu().numpy()
            held=tape["proposal"][launches.index(t)];last=t
            action_errors.append(float(np.abs(commands[:,:6]-held[:,:6]).max()))
            gripper_mismatches+=int((commands[:,6]!=held[:,6]).sum())
    assert results and gripper_mismatches==0 and max(action_errors)<.03
    print(json.dumps(dict(id=str(tape["id"]),available=results,regular_proposals=len(action_errors),
            max_continuous_command_difference=max(action_errors),gripper_mismatches=gripper_mismatches),indent=2))


if __name__=="__main__":check(sys.argv[1])
