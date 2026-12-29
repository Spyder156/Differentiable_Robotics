"""Measure the role of learned position vectors when all twelve robot observations are identical."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from native import Controller,read_actor
from revision import restored
from register import sha


@torch.inference_mode()
def evaluate(root):
    plan=json.loads((root/"protocol.json").read_text());responses=[]
    with np.load(root/"inputs/text_clip.npz") as f:
        langs=torch.tensor((f["tokens"]*f["mask"][...,None]).sum(1)/f["mask"].sum(1)[:,None],device="cuda",dtype=torch.float32)
    torch.set_float32_matmul_precision("highest")
    for s in plan["seeds"]:
        actor=read_actor(root/"models"/f"bidi_{s}.pt")
        old=actor.pos.detach().clone()
        for c in plan["cases"]:
            p=root/"native"/f"{c['suite']}_t{c['task']:02d}_i{c['init']:02d}_full_{s}.npz"
            with np.load(p) as f:
                z=f["z"][0];q=f["q"][0];task=int(f["task_index"]);actual=f["proposal"][0];t=0
            ctr=Controller(actor,langs[task]);ctr.hist.append((z,q,np.zeros(7,np.float32),t))
            source=ctr.batch();assert all(torch.equal(v[:,0],v[:,-1]) for v in source[:4])
            for precision in ("bf16","fp32"):
                for positions in ("trained","zero"):
                    actor.pos.copy_(old) if positions=="trained" else actor.pos.zero_()
                    with torch.autocast("cuda",dtype=torch.bfloat16,enabled=precision=="bf16"):
                        prefix,full=restored(actor,source,"prefix_only")
                        a=actor.native(actor.plan(prefix)[0].float())[0].cpu().numpy()
                        b=actor.native(actor.plan(full)[0].float())[0].cpu().numpy()
                    if precision=="bf16" and positions=="trained":
                        assert np.array_equal(actual,b)
                    delta=np.abs(a[:10]-b[:10])
                    responses.append(dict(**c,seed=s,precision=precision,positions=positions,
                        arm_mean_abs=float(delta[:,:6].mean()),arm_max_abs=float(delta[:,:6].max()),
                        first_arm_max_abs=float(delta[0,:6].max()),jaw_commands_changed=int((delta[:,6]>0).sum()),
                        historical_memory_rms=float((full[:,:-1]-prefix[:,:-1]).float().square().mean().sqrt()),
                        current_memory_max_abs=float((full[:,-1]-prefix[:,-1]).float().abs().max())))
            actor.pos.copy_(old)
    summary={}
    for precision in ("bf16","fp32"):
        for positions in ("trained","zero"):
            rr=[r for r in responses if r["precision"]==precision and r["positions"]==positions]
            summary[precision+"/"+positions]=dict(decisions=len(rr),
                arm_mean_abs=float(np.mean([r["arm_mean_abs"] for r in rr])),
                largest_arm_change=max(r["arm_max_abs"] for r in rr),
                largest_reset_command_change=max(r["first_arm_max_abs"] for r in rr),
                reset_commands_with_arm_change=sum(r["first_arm_max_abs"]>0 for r in rr),
                jaw_commands_changed=sum(r["jaw_commands_changed"] for r in rr),
                mean_historical_memory_rms=float(np.mean([r["historical_memory_rms"] for r in rr])))
    assert len(responses)==384 and all(r["current_memory_max_abs"]==0 for r in responses)
    output=dict(program=sha(Path(__file__)),physical_reset_decisions=96,summary=summary,rows=responses,
        scope="Same measured initial image, proprioception, instruction, preceding zero command and timestamp in every slot. Change only the trained slot vectors in memory for this numerical counterfactual. Both history readouts use the same position assignment. This is an action-proposal diagnostic with no changed native policy parameters saved.")
    p=root/"reset_positions.json";tmp=p.with_suffix(".part");tmp.write_text(json.dumps(output,indent=2));tmp.replace(p)


if __name__=="__main__":evaluate(Path(sys.argv[1]))
