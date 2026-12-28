"""Isolate whether an ACT decoder benefits from revising earlier, already observed image tokens."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse,json,os,sys
import numpy as np
import torch
from native import Camera,Controller,atomic_json,observe_trial,read_actor
from data import Bank
from register import sha
from vector import store


def register(root):
    study=root/"revision";study.mkdir(exist_ok=True)
    for f in ("locks","native","calibration"):(study/f).mkdir(exist_ok=True)
    spec=dict(seeds=[11,22,33],kinds=["causal","bidi"],readouts=["revised","prefix_only"],cases=[dict(suite=s,task=k,init=i,exposure="unseen" if s=="10" else "familiar")for s in ("spatial","object","goal","10")for k in (3,7)for i in (6,46)],
              experiment="Same frozen trained ACT and same 12-frame observed window. For the first 11 memory tokens, evaluate the identical transformer 12 times in one equal-size batch. The revised arm permits keys from the whole observed window at every token. Prefix-only hides keys after each earlier token's own tick. Correct common batched-kernel bias by adding only (masked − all-allowed) to the corresponding original actor token. Keep the final token byte-identical to the normal actor. Both schemes pass all 12 vectors into the unchanged decoder and apply 10 of 20 commands.",
              hypothesis="One can test whether historical token revision itself matters, while preserving the newest recontextualized token. A strictly triangular actor supplies a numerical negative control. Primary native endpoint: verified placements paired within seed/task/start; secondary target lifts and parent-plan perturbation. Higher computation of the interventions relative to the operating ACT is explicitly diagnostic, with matched tensor sizes and call counts between interventions.",
              ends="Fresh cases, all 3 frozen fit seeds, no actor training or threshold fitting. Report average native mean and event-stratified normalized token distance on source holdout; source temporal rows never align different demonstrations.",
              root_protocol=sha(root/"protocol.json"),code=sha(Path(__file__)))
    dest=study/"protocol.json"
    if dest.exists():assert json.loads(dest.read_text())==spec
    else:atomic_json(dest,spec)
    return study,spec


def restored(actor,obs,mode):
    z,q,p,t,lang=obs;B,H=z.shape[:2]
    assert actor.cfg.kind in ("causal","bidi")
    x=actor.visual((z-actor.vm)/actor.vs,(q-actor.qm)/actor.qs,p,t.float(),lang)+actor.pos[:H]
    causal=actor.mask[:H,:H]if actor.visual.causal else None
    normal=actor.context(x,mask=causal)
    tiled=x[:,None].expand(B,H,H,-1).reshape(B*H,H,-1).contiguous()
    keep=torch.arange(H,device=x.device)[None,:]>torch.arange(H,device=x.device)[:,None]
    if mode=="revised":keep=torch.zeros_like(keep)
    mask=keep[None].expand(B,H,H).reshape(B*H,H)
    baseline=actor.context(tiled,mask=causal,src_key_padding_mask=torch.zeros_like(mask)).reshape(B,H,H,-1)
    altered=actor.context(tiled,mask=causal,src_key_padding_mask=mask).reshape(B,H,H,-1)
    i=torch.arange(H,device=x.device)
    represented=normal+(altered[:,i,i].float()-baseline[:,i,i].float()).to(normal.dtype)
    # Both conditions present the precise same original current token to the ACT decoder.
    result=torch.cat([represented[:,:-1],normal[:,-1:]],1);return result,normal


@torch.inference_mode()
def calibration(root,kind,seed):
    study,spec=register(root);dest=study/"calibration"/f"{kind}_{seed}.json"
    if dest.exists():return
    actor=read_actor(root/"models"/f"{kind}_{seed}.pt");bank=Bank(root,("validation",));summary={}
    torch.set_float32_matmul_precision("highest")
    for prec in ("fp32","bf16"):
        obs_hist=[];native_delta=[];latest=[];ordinary=[];mask_error=[];action_counts=[];windows=[]
        for ix in bank.held("validation",61).split(9):
            obs,a,_,_,_,_=bank.batch(ix,12,20)
            with torch.autocast("cuda",dtype=torch.bfloat16,enabled=prec=="bf16"):
                u,normal=restored(actor,obs,"revised");v,_=restored(actor,obs,"prefix_only")
                command=actor.native(actor.plan(u)[0].float())[:,:10];alt=actor.native(actor.plan(v)[0].float())[:,:10]
                ref=actor.native(actor.plan(normal)[0].float())[:,:10]
                # Recompute an isolated cutoff from scratch, independently of padded-batch packing.
                j=5;cut=tuple(f[:,:j+1]if k<4 else f for k,f in enumerate(obs));short=actor.mix(*cut)[:,-1]
            obs_hist.append((u-v).float().square().mean(-1).sqrt().cpu().numpy());latest.append(float((u[:,-1]-v[:,-1]).abs().max()));ordinary.append(float((ref-command).abs().max()))
            mask_error.append(float((short-v[:,j]).abs().max()));native_delta.append((command[...,:6]-alt[...,:6]).abs().flatten().cpu().numpy())
            action_counts.append(int((command[...,6]!=alt[...,6]).sum()));windows.append(len(ix))
        arr=np.concatenate(obs_hist);assert max(latest)==0 and max(ordinary)==0
        if prec=="fp32":
            assert max(mask_error)<.001,(kind,"prefix mask",max(mask_error))
            if kind=="causal":assert arr.max()<.001,(kind,arr.max())
        summary[prec]=dict(windows=sum(windows),last_token_max_abs=max(latest),separate_short_prefix_max_abs=max(mask_error),
             original_command_max_abs_against_full_revised=max(ordinary),history_rms_by_age=arr.mean(0).tolist(),largest_per_token_rms=float(arr.max()),
             arm_mean_absolute_change=float(np.concatenate(native_delta).mean()),changed_jaw= sum(action_counts),tested_commands=sum(windows)*10)
    atomic_json(dest,summary)


class RevisionController(Controller):
    def __init__(self,actor,lang,mode):super().__init__(actor,lang);self.mode=mode;self.shift=[]
    @torch.inference_mode()
    def step(self,z,q,t):
        self.hist.append((z.copy(),q.copy(),self.previous.copy(),t));mem=None
        if t%10==0:
            with torch.autocast("cuda",dtype=torch.bfloat16):mem,original=restored(self.actor,self.batch(),self.mode);normalized=self.actor.plan(mem)[0].float()
            self.shift.append((original-mem).float().square().mean(-1).sqrt()[0].cpu().numpy())
            self.plan=self.actor.native(normalized)[0].cpu().numpy();self.age=0
        cmd=self.plan[self.age].copy();self.previous=cmd;self.age+=1;return cmd,mem
    def measurements(self):return dict(revision_rms=np.stack(self.shift))


@torch.inference_mode()
def run(root,seed,width,port):
    study,spec=register(root);paths={k:root/"models"/f"{k}_{seed}.pt"for k in spec["kinds"]}
    sig=dict(protocol=sha(study/"protocol.json"),weights={k:sha(p)for k,p in paths.items()},checks={k:sha(study/"calibration"/f"{k}_{seed}.json")for k in paths},seed=seed,
             runtime={f:sha(root/"code"/f)for f in ("revision.py","native.py","vector.py","actor.py")})
    lock=study/"locks"/f"s{seed}.json"
    if lock.exists():assert json.loads(lock.read_text())==sig
    else:atomic_json(lock,sig)
    torch.set_float32_matmul_precision("highest");sys.path.insert(0,str(root/"inputs"));from sim_client import Sim
    cam=Camera(root/"inputs",Path(os.environ["INERTIA_V1C"]));pool=ThreadPoolExecutor(width)
    def new(i):return Sim(port=port+i,server=str(root/"inputs/server.py"),log=str(root/"logs"/f"revision_native_{i}.log"))
    envs=list(pool.map(new,range(width)))
    try:
        for k in spec["kinds"]:
            model=read_actor(paths[k])
            for mode in spec["readouts"]:
                tag=f"{k}_{mode}_{seed}";jobs=[]
                def factory(a,l):return RevisionController(a,l,mode)
                for c in spec["cases"]:
                    out=study/"native"/f"{c['suite']}_t{c['task']:02d}_i{c['init']:02d}_{tag}.npz"
                    if not out.exists():jobs.append((c,out))
                for j in range(0,len(jobs),width):
                    batch=jobs[j:j+width]
                    def reset(it):
                        i,(c,_)=it;return envs[i].fresh_reset(c["suite"],c["task"],c["init"])
                    ob=list(pool.map(reset,enumerate(batch)))
                    gen={i:observe_trial(envs[i],cam,model,root,tag,c,x,sha(lock),factory,sig["weights"][k])for i,((c,_),x)in enumerate(zip(batch,ob))}
                    frames={i:next(v)for i,v in gen.items()}
                    while frames:
                        ids=list(frames);z=cam.encode([frames[i]for i in ids]);cmd=[gen[i].send(v)for i,v in zip(ids,z)]
                        values=list(pool.map(lambda pair:envs[pair[0]].step(pair[1]),zip(ids,cmd)))
                        for i,v in zip(ids,values):
                            try:frames[i]=gen[i].send(v)
                            except StopIteration as end:
                                d=end.value;store(batch[i][1],d);print(batch[i][1].stem,d["steps"],int(d["success"]),flush=True);del frames[i]
    finally:list(pool.map(lambda e:e.close(),envs));pool.shutdown()
    (study/"locks"/f"s{seed}.complete").write_text("complete\n")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("command",choices=("register","calibration","native"));p.add_argument("root",type=Path);p.add_argument("--seed",type=int);p.add_argument("--kind");p.add_argument("--width",type=int,default=5);p.add_argument("--port",type=int,default=22645);a=p.parse_args();register(a.root)
    if a.command=="calibration":calibration(a.root,a.kind,a.seed)
    if a.command=="native":run(a.root,a.seed,a.width,a.port)
