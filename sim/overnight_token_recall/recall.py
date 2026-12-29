"""Revisit every historical token, none, or three selected by the trained action decoder."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

from native import Camera,Controller,atomic_json,observe_trial,read_actor
from register import sha
from revision import restored
from vector import store


SEEDS=(11,22,33)
MODES=("full","prefix","attention","donor")


def read(p):return json.loads(p.read_text())


def sealed(p,value):
    if p.is_file():assert read(p)==value,p
    else:atomic_json(p,value)


def register(root):
    assert (root/"stage.ready").exists()
    parents={s:read(root/"parents"/f"bidi_{s}.json") for s in SEEDS}
    assert all(v["camera"]==sha(root/"original_camera.pt") for v in parents.values())
    weights={f"bidi_{s}":sha(root/"models"/f"bidi_{s}.pt") for s in SEEDS}
    for s,v in parents.items():assert v["weights"][f"bidi_{s}"]==weights[f"bidi_{s}"]
    cases=[dict(suite=u,task=i,init=n,exposure="unseen" if u=="10" else "familiar")
           for u in ("spatial","object","goal","10") for i in (2,8) for n in (20,38)]
    data=dict(cases=cases,seeds=list(SEEDS),modes=list(MODES),parent_case_ids=[[s,i] for s in ("spatial","object","goal","10") for i in (3,7)],
        weights=weights,camera=parents[11]["camera"],donors=sha(root/"donors/manifest.json"),
        implementation=sha(Path(__file__)),runtime={p.name:sha(p) for p in sorted((root/"code").glob("*.py")) if p.name not in ("score.py","recall.py")},
        primary="Confirm that revising old tokens helps the same frozen ACT on eight different instruction identities. Compare three actually observed historical tokens chosen by ordinary ACT decoder cross-attention versus the same budget of ages from another source demonstration. Retain the fully mixed current token in every condition. All 16 registered starts, three fitted motor seeds, native whole goals. The geometry cutter is absent in this module-specific intervention.",
        selector="Average normalized cross-attention over the four decoder layers, six heads and first ten executed action queries. Rank the eleven historical keys. Exclude the current state and latent from the ranking; both remain available to the decoder. Keep the selected vectors revised with later observations already received. Other historical tokens retain their original prefix reading. No attention labels, landmark detectors or reward retuning.",
        donor="Source-only collection, first numerical demonstration ID per familiar task. Deterministically select one other instruction's episode by physical case and fit seed, holding donor fixed across methods. At each action call use the donor mask at the latest available source plan age (in ticks from episode start). This controls the distribution of positions learned by the decoder without conditioning on this rollout's scene.")
    p=root/"protocol.json"
    if not p.exists():assert not list((root/"native").glob("*.npz"))
    sealed(p,data);return data


def qk(module,query,key):
    w=module.embed_dim;h=module.num_heads;d=w//h
    weight,bias=module.in_proj_weight,module.in_proj_bias
    query=F.linear(query,weight[:w],bias[:w]).reshape(len(query),-1,h,d).transpose(1,2)
    key=F.linear(key,weight[w:2*w],bias[w:2*w]).reshape(len(key),-1,h,d).transpose(1,2)
    with torch.autocast("cuda",enabled=False):
        return (query.float()@key.float().transpose(-1,-2)/math.sqrt(d)).softmax(-1)


def full_plan_and_attention(actor,memory):
    layers=[];hooks=[]
    def record(module,args):
        layers.append(qk(module,args[0],args[1])[:,:,:10,:11].mean((1,2)))
    for layer in actor.decoder.layers:
        hooks.append(layer.multihead_attn.register_forward_pre_hook(record))
    try:plan=actor.native(actor.plan(memory)[0].float())
    finally:
        for hook in hooks:hook.remove()
    assert len(layers)==4
    attn=torch.stack(layers).mean(0)
    return plan,attn


def top(attention):
    # Stable order gives the earlier slot precedence only for mathematically tied scores.
    return torch.argsort(attention,descending=True,stable=True,dim=-1)[:,:3]


class Recalled(Controller):
    def __init__(self,actor,language,mode,donor,episode):
        super().__init__(actor,language)
        self.mode=mode;self.donor=donor;self.episode=episode
        self.records={k:[] for k in ("selected_slots","decoder_attention","revision_rms","normal_current","donor_episode","source_full_plan")}
    def step(self,z,q,t):
        self.hist.append((z.copy(),q.copy(),self.previous.copy(),t));mem=None
        if t%10==0:
            with torch.autocast("cuda",dtype=torch.bfloat16):
                prefix,normal=restored(self.actor,self.batch(),"prefix_only")
                proposed,attention=full_plan_and_attention(self.actor,normal)
                choice=torch.zeros((1,11),dtype=torch.bool,device=normal.device)
                if self.mode=="full":choice.fill_(True)
                elif self.mode=="attention":choice.scatter_(1,top(attention),True)
                elif self.mode=="donor":
                    ix=min(t//10,len(self.donor["slots"])-1)
                    choice[0,self.donor["slots"][ix]]=True
                else:assert self.mode=="prefix"
                mem=torch.cat((torch.where(choice[:,:,None],normal[:,:-1],prefix[:,:-1]),normal[:,-1:]),1)
                assert torch.equal(mem[:,-1],normal[:,-1])
                self.plan=self.actor.native(self.actor.plan(mem)[0].float())[0].cpu().numpy()
            data=dict(selected_slots=choice[0].cpu().numpy(),decoder_attention=attention[0].cpu().numpy(),
                revision_rms=(normal[:,:-1]-prefix[:,:-1]).float().square().mean(-1).sqrt()[0].cpu().numpy(),
                normal_current=normal[0,-1].half().cpu().numpy(),donor_episode=self.episode,source_full_plan=proposed[0].cpu().numpy())
            for key,v in data.items():self.records[key].append(v)
            self.age=0
        cmd=self.plan[self.age].copy();self.previous=cmd;self.age+=1
        return cmd,mem
    def measurements(self):return {k:np.asarray(v) for k,v in self.records.items()}


@torch.inference_mode()
def donors(root):
    spec=register(root);path=root/"donor_masks.json"
    if path.exists():return read(path)
    bank=read(root/"donors/manifest.json")
    with np.load(root/"inputs/text_clip.npz") as f:
        language=torch.tensor((f["tokens"]*f["mask"][...,None]).sum(1)/f["mask"].sum(1)[:,None],device="cuda",dtype=torch.float32)
    data={}
    for s in SEEDS:
        actor=read_actor(root/"models"/f"bidi_{s}.pt");arm={};data[str(s)]=arm
        for r in bank:
            p=root/"donors"/r["file"];assert sha(p)==r["sha256"]
            with np.load(p) as f:
                fz=f["trained"].astype("f");fq=f["state"].astype("f");fa=f["actions"].astype("f")
            ticks=np.arange(0,len(fa),10); ix=np.maximum(0,ticks[:,None]+np.arange(-11,1))
            prior=fa[np.maximum(ix-1,0)]*(ix>0)[:,:,None]
            obs=[torch.as_tensor(v,device="cuda") for v in (fz[ix],fq[ix],prior,ix)]
            with torch.autocast("cuda",dtype=torch.bfloat16):
                mem=actor.mix(*obs,language[r["task"]].expand(len(ticks),-1))
                _,scores=full_plan_and_attention(actor,mem)
            arm[str(r["id"])]=dict(task=r["task"],ticks=ticks.tolist(),slots=top(scores).cpu().tolist())
    sealed(path,data);return data


def pick_donor(bank,case,seed,task_idx):
    options=sorted([int(k) for k,v in bank.items() if v["task"]!=task_idx])
    identity=f"{case['suite']}/{case['task']}/{case['init']}/{seed}".encode()
    episode=options[int.from_bytes(hashlib.sha256(identity).digest()[:8],"big")%len(options)]
    return bank[str(episode)],episode


@torch.inference_mode()
def parity(root):
    p=root/"parity.json"
    if p.is_file():return
    bank=donors(root)["11"];actor=read_actor(root/"models/bidi_11.pt")
    cam=Camera(root/"inputs",root/"original_camera.pt")
    with np.load(root/"source_probe/source_pixels.npz") as f:imgs=f["rgb"];truth=f["expected"].astype("f")
    actual=np.concatenate([cam.encode(imgs[i:i+8]) for i in range(0,len(imgs),8)]).astype("f")
    cosine=(actual*truth).sum(1)/(np.linalg.norm(actual,axis=1)*np.linalg.norm(truth,axis=1))
    assert cosine.min()>.998
    cross=actor.decoder.layers[0].multihead_attn
    generator=torch.Generator(device="cuda").manual_seed(309)
    query=torch.randn((2,20,192),device="cuda",generator=generator)
    keys=torch.randn((2,13,192),device="cuda",generator=generator)
    _,reference_weights=cross(query,keys,keys,need_weights=True,average_attn_weights=False)
    attention_error=float((reference_weights-qk(cross,query,keys)).abs().max())
    assert attention_error < 1e-5,attention_error
    stats={}
    for name,mode in (("revised","full"),("prefix_only","prefix")):
        with np.load(root/"source_probe"/f"spatial_t03_i06_bidi_{name}_11.npz") as f:
            token=int(f["task_index"]);donor,episode=pick_donor(bank,dict(suite="spatial",task=3,init=6),11,token)
            ctr=Recalled(actor,cam.language[token],mode,donor,episode)
            z,q,a=f["z"],f["q"],f["a"];outputs=[]
            for j,(v,state) in enumerate(zip(z,q)):
                command,_=ctr.step(v,state,j);outputs.append(command);ctr.previous=a[j].copy()
            delta=np.abs(np.stack(outputs)-a)
            stats[mode]=dict(controls=len(q),identical=bool(np.array_equal(np.stack(outputs),a)),maximum=float(delta.max()))
            assert stats[mode]["identical"],stats
    sealed(p,dict(source_camera_minimum_cosine=float(cosine.min()),source_seed=11,attention_weight_maximum_error=attention_error,archived_action_parity=stats))


@torch.inference_mode()
def run(root,width):
    torch.set_float32_matmul_precision("highest")
    spec=register(root);bank=donors(root);parity(root)
    sys.path.insert(0,str(root/"inputs"));from sim_client import Sim
    cam=Camera(root/"inputs",root/"original_camera.pt");pool=ThreadPoolExecutor(width)
    def boot(i):return Sim(port=23830+i,server=str(root/"inputs/server.py"),log=str(root/"logs"/f"sim_{i}.log"))
    envs=list(pool.map(boot,range(width)))
    try:
        for seed in SEEDS:
            model=read_actor(root/"models"/f"bidi_{seed}.pt");wh=spec["weights"][f"bidi_{seed}"]
            for mode in MODES:
                jobs=[(c,root/"native"/f"{c['suite']}_t{c['task']:02d}_i{c['init']:02d}_{mode}_{seed}.npz") for c in spec["cases"]]
                jobs=[pair for pair in jobs if not pair[1].exists()]
                for j in range(0,len(jobs),width):
                    pack=jobs[j:j+width]
                    def reset(item):
                        i,(c,_)=item;return envs[i].fresh_reset(c["suite"],c["task"],c["init"])
                    obs=list(pool.map(reset,enumerate(pack))); trials={};frames={}
                    for i,((c,_),state) in enumerate(zip(pack,obs)):
                        task=cam.ids[cam.clean(state["task"])];donor,ep=pick_donor(bank[str(seed)],c,seed,task)
                        def controller(a,l,d=donor,e=ep):return Recalled(a,l,mode,d,e)
                        trials[i]=observe_trial(envs[i],cam,model,root,mode+"_"+str(seed),c,state,sha(root/"protocol.json"),controller,wh)
                        frames[i]=next(trials[i])
                    while frames:
                        ids=list(frames);encoded=cam.encode([frames[i] for i in ids])
                        cmds=[trials[i].send(v) for i,v in zip(ids,encoded)]
                        new=list(pool.map(lambda pair:envs[pair[0]].step(pair[1]),zip(ids,cmds)))
                        for i,state in zip(ids,new):
                            try:frames[i]=trials[i].send(state)
                            except StopIteration as end:
                                store(pack[i][1],end.value); del frames[i]
                                print(pack[i][1].stem,int(end.value["success"]),flush=True)
    finally:
        list(pool.map(lambda e:e.close(),envs));pool.shutdown()
    (root/"native.complete").write_text("192 complete native trajectories.\n")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("--width",type=int,default=4)
    args=p.parse_args();run(args.root,args.width)
