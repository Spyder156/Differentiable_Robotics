"""Fit full-dimensional timing from actual single-decision terminal counterfactuals."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from transfer_design import atomic,sha
from transfer_fit import FrozenClock


def paired_data(root):
    spec=json.loads((root/"protocol.json").read_text())
    with np.load(root/"inputs/text_clip.npz") as f:
        lang=(f["tokens"]*f["mask"][:,:,None]).sum(1)/f["mask"].sum(1)[:,None]
    keys=["decision_z","decision_q","decision_previous","decision_t","decision_plan"]
    values={k:[] for k in keys}
    rows=[]
    for c in spec["cases"]:
        name=f"{c['suite']}_t{c['task']:02}_i{c['init']:02}.npz"
        at=c["block"]+6
        with np.load(root/"native/early"/name) as a, np.load(root/"native/late"/name) as b:
            for tape,k in ((a,"early"),(b,"late")):
                assert tape["lock"].item()==sha(root/"protocol.json") and tape["checkpoint"].item()==spec["motor"]
                n=int(tape["steps"])
                expected=[i for i in range(n) if i%10==0]
                if k=="early":
                    expected=[i for i in expected if i!=c["block"]+10]
                    if at<n:expected.append(at)
                assert np.array_equal(tape["launch"],sorted(expected))
            assert np.array_equal(a["start"],b["start"])
            reached=len(a["a"])>at
            assert reached==(len(b["a"])>at)
            for k in ("q","img","z"):
                assert np.array_equal(a[k][:at+1],b[k][:at+1]),(name,k)
            assert np.array_equal(a["a"][:at],b["a"][:at])
            if reached:
                for k in keys:
                    assert np.array_equal(a[k],b[k]),(name,k)
                    values[k].append(a[k].astype("f"))
            else:
                assert int(a["success"])==int(b["success"])
                for k,shape in zip(keys,((8,2304),(8,8),(8,7),(8,),(10,7))):
                    values[k].append(np.zeros(shape,"f"))
            rows.append(dict(**c,id=name,reached=reached,early=int(a["success"]),late=int(b["success"])))
    dev=lambda x:torch.as_tensor(np.stack(x),device="cuda",dtype=torch.float32)
    data={k:dev(v) for k,v in values.items()}
    data["language"]=dev([lang[r["task_index"]] for r in rows])
    data["adv"]=dev([r["early"]-r["late"] for r in rows])
    data["late"]=dev([r["late"] for r in rows])
    return rows,data


def predict(net,stats,d,ix):
    return net.hazard(d["decision_z"][ix],d["decision_q"][ix],d["decision_previous"][ix],d["decision_t"][ix]*.05,
                      d["language"][ix],d["decision_plan"][ix],0,stats)[0].clamp(.00001,.99999)


def run(root):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    rows,data=paired_data(root)
    atomic(root/"matched_pairs.json",rows)
    (root/"models").mkdir(exist_ok=True)
    idx=lambda pred:torch.tensor([i for i,r in enumerate(rows) if pred(r)],device="cuda",dtype=torch.long)
    for fold in (0,1):
        tr=idx(lambda r:r["fold"]==fold and not r["validation"] and r["reached"])
        va=idx(lambda r:r["fold"]==fold and r["validation"] and r["reached"])
        te=idx(lambda r:r["fold"]!=fold)
        for rule in ("turn","direct"):
            ck=torch.load(root/"initial"/f"{rule}_{fold}_11.pt",map_location="cuda",weights_only=True)
            for seed in (11,22,33):
                torch.manual_seed(seed)
                net=FrozenClock(rule).cuda()
                net.load_state_dict(ck["state"])
                net.eval()
                with torch.no_grad():
                    prior=predict(net,ck["stats"],data,tr).detach()
                    original=predict(net,ck["stats"],data,te).tolist()
                opt=torch.optim.AdamW(net.parameters(),lr=.00015,weight_decay=.0003)
                positive=float(data["adv"][tr].abs().mean().clamp_min(1/len(tr)))
                best=-2.
                checks={}
                tag=f"{rule}_{fold}_{seed}"
                file=root/"models"/(tag+".pt")
                for step in range(241):
                    if step in (0,40,120,240):
                        net.eval()
                        with torch.no_grad():
                            v=predict(net,ck["stats"],data,va)
                            score=float((data["late"][va]+v*data["adv"][va]).mean())
                        checks[str(step)]=score
                        if score>best+1e-7:
                            best=score
                            chosen=step
                            tmp=file.with_suffix(".part")
                            torch.save(net.state_dict(),tmp)
                            tmp.replace(file)
                    if step==240:break
                    ix=torch.randint(len(tr),(24,),device="cuda")
                    p=predict(net,ck["stats"],data,tr[ix])
                    q=prior[ix]
                    kl=p*(p/q).log()+(1-p)*((1-p)/(1-q)).log()
                    loss=(-p*data["adv"][tr[ix]]/positive+.02*kl).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
                    opt.step()
                net.load_state_dict(torch.load(file,map_location="cuda",weights_only=True))
                with torch.no_grad():post=predict(net,ck["stats"],data,te).tolist()
                atomic(file.with_suffix(".json"),dict(rule=rule,fold=fold,seed=seed,weight=sha(file),initial=sha(root/"initial"/f"{rule}_{fold}_11.pt"),
                       chosen=chosen,validation=checks,train_pairs=len(tr),validation_pairs=len(va),eval_indices=te.tolist(),
                       source_ids=sorted({r["task_index"] for r in rows if r["fold"]==fold}),base=original,outcome_fit=post))
                print(tag,chosen,best,flush=True)
    (root/"fit.complete").write_text("12 independently selected source-only clocks.\n")


if __name__=="__main__":
    run(Path(sys.argv[1]))
