"""Measure which part of the enriched trajectory carries goal and grasp information."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from joint import JointActor
from pick_transfer import analyze, descriptors, gallery, prepare
from protocol import sha


def register(root):
    out=root/"representation_parts";out.mkdir(exist_ok=True)
    data=dict(arms=["direct","turn"],seeds=[11,22,33],components=["camera","learned","full"],
        model="The enriched 2304-vector equals source-standardized INERTIA plus the learned expansion of the goal-conditioned mixed token. Report each independently in its emitted coordinates. All networks and policies remain frozen.",
        binding="Same eight previously recorded physical histories from the fixed actor in the two bowl and two bottle destination tasks, at both native starts. Change only the destination language on identical windows. Evaluate every second tick from tick eight. Aggregate causal goal effects equally per recorded tape, then seed.",
        acquisition="Use the already registered physical acquisition train gallery and evaluation sets, plus the complete new low-force acquisition set. Compare signed direction change and last state of the standardized camera stream, learned contribution and their actual sum. Evaluation uses exactly the original normalized signed retrieval and excludes the query instruction. No new training.",
        interpretation="Post-hoc mechanistic study. Removing a component here reads its representation in isolation. No such ablated policy is deployed or selected.")
    p=out/"protocol.json"
    if p.exists():assert json.loads(p.read_text())==data
    else:p.write_text(json.dumps(data,indent=2))
    return out


def measure(path):
    v=torch.diff(path[:,-3:].float(),dim=1)
    return torch.nn.functional.normalize(v[:,-1],dim=-1)-torch.nn.functional.normalize(v[:,-2],dim=-1)


def features(net,z,q,u,t,g):
    _,path=net.observe(z,q,u,t,g)
    raw=(z-net.vm)/net.vs
    return raw,path-raw,path


def bound(root,net):
    pairs={10:17,17:10,11:14,14:11}
    with np.load(root/"inputs/text_clip.npz") as a:
        langs=torch.tensor((a["tokens"]*a["mask"][...,None]).sum(1)/a["mask"].sum(1)[:,None],device="cuda",dtype=torch.float32)
    results=[]
    for p in sorted((root/"native/fixed_11_fixed").glob("goal_*.npz")):
        with np.load(p) as f:
            task=int(f["task_index"])
            if task not in pairs:continue
            q,z=f["q"],f["z"];u=np.concatenate([np.zeros((1,7),"f"),f["a"][:-1]])
        ticks=np.arange(8,len(q),2)[:,None]+np.arange(-7,1)
        data=[torch.as_tensor(x[ticks],device="cuda").float() for x in (z,q,u)]
        ts=torch.tensor(ticks,device="cuda");records=[]
        for start in range(0,len(ts),24):
            sel=slice(start,start+24);n=len(ts[sel])
            with torch.autocast("cuda",dtype=torch.bfloat16):
                by_goal=[features(net,*[a[sel] for a in data],ts[sel],langs[i].expand(n,-1)) for i in (task,pairs[task])]
            raw,learned,total=by_goal[0]
            def last(x):return (x[:,-1]-x[:,-2]).float().norm(dim=-1)
            def cos(a,b):return torch.nn.functional.cosine_similarity(measure(a),measure(b),dim=-1)
            row=torch.stack([last(learned)/(last(raw)+1e-6),cos(total,raw),cos(total,learned),
                cos(total,by_goal[1][2]),cos(learned,by_goal[1][1]),
                (measure(total)-measure(by_goal[1][2])).norm(dim=-1),
                (measure(learned)-measure(by_goal[1][1])).norm(dim=-1)],dim=1)
            records.append(row.cpu().numpy())
        pooled=np.concatenate(records)
        results.append(dict(tape=p.stem,n=len(pooled),medians=np.median(pooled,axis=0).tolist()))
    assert len(results)==8
    return results


@torch.inference_mode()
def run(root):
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.16)
    out=register(root)
    orig,xa,la=prepare(root,root/"data/acquisition_transfer")
    fresh,xb,lb=prepare(root,root/"data/gentle_acquisition_transfer")
    train=[r["instruction"] for r in orig if r["split"]=="train"]
    for r in fresh:r["split"]="newlayout" if r["instruction"] in train else "newtask"
    allrows=orig+fresh
    inputs=[torch.tensor(np.concatenate([a,b]),device="cuda") for a,b in zip(xa,xb)]
    del xa,xb
    lang=torch.cat([la,lb])
    binding={};retrieval={};weights={}
    for method in ("direct","turn"):
        across={}
        for seed in (11,22,33):
            tag=f"{method}_{seed}";w=root/"models"/(tag+".pt");weights[tag]=sha(w)
            assert weights[tag]==json.loads((root/"locks"/(tag+".json")).read_text())["weight"]
            net=JointActor(method).cuda().eval();net.load_state_dict(torch.load(w,map_location="cpu",weights_only=True)["state"])
            binding[tag]=bound(root,net)
            blocks={k:[] for k in ("camera","learned","full")}
            for first in range(0,len(lang),24):
                s=slice(first,first+24);z,q,u,t=[a[s] for a in inputs]
                with torch.autocast("cuda",dtype=torch.bfloat16):parts=features(net,z.float(),q.float(),u.float(),t,lang[s])
                for k,b in zip(blocks,parts):blocks[k].append(b[:,-3:].float().cpu().numpy())
            for k,pieces in blocks.items():
                ds=descriptors(np.concatenate(pieces))
                ds={i:ds[i] for i in ("state","signed_turn")}
                pred=gallery(ds,ds,allrows)
                for axis,p in pred.items():across.setdefault(k+"/"+axis,[]).append(p)
            del net,blocks
        for k,ps in across.items():
            p=np.mean(ps,axis=0)
            retrieval[method+"/"+k]={"original":analyze(p[:len(orig)],orig),"gentle":analyze(p[len(orig):],fresh)}
    truth=json.loads((root/"pick_transfer/scores.json").read_text())["results"]
    for m in ("direct","turn"):
        actual=retrieval[m+"/full/signed_turn"]["original"]["newtask"]
        ref=truth[m+"_ensemble/natural"]["signed_turn"]["newtask"]
        assert actual["pairs"]==ref["pairs"] and abs(actual["points"]-ref["points"])<=1.0
    report=dict(weights=weights,original_queries=len(orig),new_queries=len(fresh),source_gallery=len(train),
        binding_fields=["learned/camera displacement norm","signed turn cosine full/camera","signed turn cosine full/learned","signed turn cosine across goals, full","signed turn cosine across goals, learned","signed change difference across goals, full","signed change difference across goals, learned"],
        binding=binding,retrieval=retrieval,protocol=sha(out/"protocol.json"))
    (out/"scores.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    (out/"complete").write_text("frozen native and acquisition histories checked\n")


if __name__=="__main__":
    (register if sys.argv[1]=="register" else run)(Path(sys.argv[2]))

