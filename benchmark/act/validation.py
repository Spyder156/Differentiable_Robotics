"""Checkpoint-only treatment of all 160 held expert demos, with the held prior mean."""
import numpy as np,torch
from fit import Bank,R,dump
@torch.inference_mode()
def val(m,step,bank):
    rows=[];ids=sorted(bank.parts['validation'])
    for at in range(0,len(ids),8):
        X,draw=bank.sample(3700+at,m.arm,len(ids[at:at+8]),'validation',ids[at:at+8])
        img,q,g,target,pad=X;q=(q-m.qm)/m.qs
        with torch.autocast('cuda',dtype=torch.bfloat16):
            v=m.encode(img);body=m.body(v,q,g)
        state=m.states(body,route=False) if m.geometric else None
        route=m.states(body,route=True) if m.geometric else None
        z=m.mean(body,route)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            y=m.plan(v[:,-1],q[:,-1],g,state,z).clamp(-1,1)
        for j,(eid,t) in enumerate(draw):
            n=int((~pad[j]).sum());err=(y[j,:,:6]-target[j,:,:6]).abs().mean(-1)
            jaw=(y[j,:,6]>0)!=(target[j,:,6]>0)
            rows.append(dict(id=int(eid),tick=int(t),task=int(g[j].argmax()),valid=n,arm=float(err[:n].mean()),gripper=float(jaw[:n].float().mean()),first10_arm=float(err[:min(n,10)].mean()),first10_gripper=float(jaw[:min(n,10)].float().mean())))
    assert len(rows)==160 and len({x['task'] for x in rows})==40
    dump(R/'profiles'/f'validation_{m.arm}_{step}.json',dict(step=step,arm=m.arm,episodes=160,tasks=40,episode_mean={k:float(np.mean([r[k] for r in rows])) for k in ('arm','gripper','first10_arm','first10_gripper')},rows=rows))
