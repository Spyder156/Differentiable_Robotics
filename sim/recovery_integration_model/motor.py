"""Fit the original ACT on identical ordinary and on-policy native input histories."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import time

import numpy as np
import torch

from actor import AttentionActor,Config
from data import Bank
from fit import objectives


ANCHOR="905bae2f3a8bf62706eab9888fa560740e8f76049d5879a15205f16101b8f1a0"


def file_hash(path):
    with path.open("rb")as f:return hashlib.file_digest(f,"sha256").hexdigest()


def atomic_json(path,val):
    tmp=path.with_suffix(".json.part");tmp.write_text(json.dumps(val,indent=2,allow_nan=False));tmp.replace(path)


def load_actor(path):
    ck=torch.load(path,map_location="cpu",weights_only=True)
    m=AttentionActor(Config(**ck["config"])).cuda()
    m.load_state_dict(ck["state"]);return m


class CorrectionBank:
    def __init__(self,language,source_manifest):
        rows=source_manifest["selected"];spec={r["filename"]:r for r in rows}
        buf={k:[]for k in ("z","q","prev","a","ticks","begin","end","task")}
        cases={};offset=0;seen=set()
        with tarfile.open(fileobj=sys.stdin.buffer,mode="r|*")as packed:
            for member in packed:
                if not member.isfile():continue
                name=Path(member.name).name;entry=spec[name];payload=packed.extractfile(member).read()
                assert hashlib.sha256(payload).hexdigest()==entry["sha256"],name
                with np.load(io.BytesIO(payload)) as f:
                    n=len(f["a"]); assert f["z"].shape==(n,2304) and f["prev"].shape==(n,7)
                    assert bool(f["success"]) and int(f["task_index"])==entry["task_index"]
                    tick=int(entry["start"]); assert 0<=tick<n and np.array_equal(f["ticks"][:n],np.arange(n))
                    a=f["a"].astype("f");p=f["prev"].astype("f")
                    assert np.max(np.abs(a[:-1]-p[1:]),initial=0)<2e-5
                    # Some recorded source demonstrations contain small analog controller noise
                    # around the two gripper commands. Keep the real targets and measured inputs.
                    assert np.all(np.isfinite(a)) and np.max(np.abs(a))<2.0
                    values=dict(z=f["z"].astype("f2"),q=f["q"][:n].astype("f"),prev=p,a=a,ticks=f["ticks"][:n].astype("i8"),
                                begin=np.full(n,offset,"i8"),end=np.full(n,offset+n-1,"i8"),task=np.full(n,int(f["task_index"]),"i8"))
                    assert values["q"].shape==(n,8)
                    for k,v in values.items():buf[k].append(v)
                cases.setdefault(entry["id"],[]).append((offset+tick,offset+n))
                offset+=n;seen.add(name)
        assert seen==set(spec) and cases
        self.case_names=sorted(cases)
        self.cases=[sorted(cases[k]) for k in self.case_names]
        self.d={k:torch.tensor(np.concatenate(v),device="cuda")for k,v in buf.items()}
        self.language=language;self.observed=torch.arange(-11,1,device="cuda");self.future=torch.arange(20,device="cuda")
        self.size=offset

    def observations(self,t):
        d=self.d;ix=(t[:,None]+self.observed).maximum(d["begin"][t,None])
        return d["z"][ix].float(),d["q"][ix],d["prev"][ix],d["ticks"][ix],self.language[d["task"][t]]

    def targets(self,t):
        d=self.d;ix=t[:,None]+self.future;end=d["end"][t,None]
        return d["a"][ix.minimum(end)],ix<=end

    def schedule(self,seed,steps,n):
        rng=np.random.default_rng(seed+1831)
        result=np.empty((steps,n),"int64")
        for i in range(steps):
            for j,case in enumerate(rng.integers(0,len(self.cases),n)):
                runs=self.cases[case];lo,hi=runs[rng.integers(len(runs))]
                if rng.random()<.5:hi=min(hi,lo+30)
                result[i,j]=rng.integers(lo,hi)
        return result


class ResidentDemos(Bank):
    """Keep the existing Bank's sampling semantics, with only one demo resident in CPU RAM."""
    def __init__(self,root):
        self.root=Path(root)
        self.design=json.loads((self.root/"data/multichunk/cache/manifest.json").read_text())["splits"]
        base=self.root/"data/encoder_v1c/features_all"
        self.ranges={};self.episodes={};total=0
        for split in ("train","validation"):
            begin=total;rows=[]
            for row in self.design[split]:
                with np.load(base/row["file"])as f:n=len(f["actions"])
                rows.append((row["id"],row["task"],total,n));total+=n
            self.episodes[split]=rows;self.ranges[split]=(begin,total)
        self.fields={name:torch.empty((total,*shape),device="cuda",dtype=dtype)for name,shape,dtype in (
            ("visual",(2304,),torch.float16),("pose",(8,),torch.float32),("action",(7,),torch.float32),
            ("begin",(),torch.long),("end",(),torch.long),("task",(),torch.long))}
        for split in self.episodes:
            for row,(_,task,offset,n)in zip(self.design[split],self.episodes[split]):
                s=slice(offset,offset+n)
                with np.load(base/row["file"])as f:
                    assert int(f["task_index"])==task
                    for src,dst in (("trained","visual"),("state","pose"),("actions","action")):
                        self.fields[dst][s].copy_(torch.from_numpy(f[src]))
                for key,val in (("begin",offset),("end",offset+n-1),("task",task)):
                    self.fields[key][s]=val
        with np.load(self.root/"inputs/text_clip.npz")as f:
            pooled=(f["tokens"]*f["mask"][...,None]).sum(1)/f["mask"].sum(1)[:,None]
        self.language=torch.tensor(pooled,device="cuda",dtype=torch.float32)
        self.steps=torch.arange(-64,65,device="cuda")


@torch.no_grad()
def ordinary_targets(anchor,bank,indices):
    out=torch.empty((bank.size,20,7),device="cuda",dtype=torch.float16)
    starts=np.array([lo for entries in bank.cases for lo,hi in entries],dtype="int64")
    unique=torch.tensor(np.union1d(indices,starts),device="cuda")
    for ix in unique.split(96):
        with torch.autocast("cuda",dtype=torch.bfloat16):
            mem=anchor.mix(*bank.observations(ix));prediction,_,_=anchor.plan(mem)
        out[ix]=anchor.native(prediction.float()).half()
    return out


@torch.no_grad()
def fork_disagreement(teacher,bank):
    ids=[lo for entries in bank.cases for lo,hi in entries]
    t=torch.tensor(ids,device="cuda")
    value=teacher[t].float();reference,valid=bank.targets(t)
    rows=[]
    for n in (1,5,20):
        mask=valid[:,:n]
        difference=value[:,:n]-reference[:,:n]
        opposite=(value[:,:n,-1]>0)!=(reference[:,:n,-1]>0)
        rows.append(dict(horizon=n,valid_commands=int(mask.sum()),forks=len(ids),
                         translation_l1_per_axis=float(difference[...,:3].abs()[mask].mean()),
                         rotation_l1_per_axis=float(difference[...,3:6].abs()[mask].mean()),
                         opposite_gripper_commands=int(opposite[mask].sum()),
                         forks_with_any_opposite_gripper=int((opposite&mask).any(1).sum())))
    return dict(source_cases=len(bank.cases),native_forks=len(ids),horizons=rows)


@torch.no_grad()
def measured_fork_fit(model,teacher,bank):
    starts=torch.tensor([lo for entries in bank.cases for lo,hi in entries],device="cuda")
    predictions=[]
    for ix in starts.split(32):
        with torch.autocast("cuda",dtype=torch.bfloat16):
            predicted,_,_=model.plan(model.mix(*bank.observations(ix)))
        predictions.append(model.native(predicted.float()))
    observed=torch.cat(predictions)
    reference,valid=bank.targets(starts)
    scores={}
    for label,target in (("source_recovery",reference),("original_act",teacher[starts].float())):
        scores[label]={}
        for n in (1,5,20):
            keep=valid[:,:n];delta=observed[:,:n]-target[:,:n]
            grip=(observed[:,:n,6]>0)==(target[:,:n,6]>0)
            scores[label][str(n)]=dict(translation_mae=float(delta[...,:3].abs()[keep].mean()),
                rotation_mae=float(delta[...,3:6].abs()[keep].mean()),gripper_same=int(grip[keep].sum()),
                commands=int(keep.sum()))
    return scores


def study(root,seeds,steps,variants):
    torch.set_num_threads(2);torch.set_float32_matmul_precision("high")
    torch.cuda.set_per_process_memory_fraction(.45);torch.backends.mha.set_fastpath_enabled(False)
    original=root/"inputs/bidi_11.pt"
    assert file_hash(original)==ANCHOR
    ordinary=ResidentDemos(root)
    anchor=load_actor(original).eval()
    manifest=json.loads((root/"source_manifest.json").read_text())
    bank=CorrectionBank(ordinary.language,manifest);begin,end=ordinary.ranges["train"]
    for seed in seeds:
        schedule=bank.schedule(seed,steps,24)
        normal=np.random.default_rng(seed+2407).integers(begin,end,(steps,24))
        shared=hashlib.sha256(schedule.tobytes()+normal.tobytes()).hexdigest()
        teacher=ordinary_targets(anchor,bank,schedule)
        if not (root/"source_fork_disagreement.json").exists():
            atomic_json(root/"source_fork_disagreement.json",fork_disagreement(teacher,bank))
        for variant in variants:
            destination=root/"models"/f"{variant}_{seed}.pt";info=destination.with_suffix(".json")
            if info.exists() or (root/"models"/f"{variant}_{seed}.archived").exists():continue
            torch.manual_seed(seed+141);torch.cuda.manual_seed(seed+917)
            m=load_actor(original).train();opt=torch.optim.AdamW(m.parameters(),lr=3e-5,weight_decay=.0003)
            start=time.monotonic();history=[]
            for step,(native_ids,demo_ids)in enumerate(zip(schedule,normal),1):
                t=torch.as_tensor(native_ids,device="cuda");dt=torch.as_tensor(demo_ids,device="cuda")
                demo_loss,command,_,_=objectives(m,ordinary.batch(dt,12,20),True)
                expected,valid=bank.targets(t)
                desired=teacher[t].float() if variant=="ordinary" else expected
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    memory=m.mix(*bank.observations(t));pred,_,_=m.plan(memory)
                err=(pred.float()-(desired-m.am)/m.astd).abs().mean(-1)
                native=(err*valid).sum()/valid.sum()
                loss=.5*(demo_loss+native)
                opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);opt.step()
                if step in (1,30,100,300,900,steps):
                    history.append(dict(step=step,ordinary_action=float(command.detach()),native_target=float(native.detach()),
                        action_head_gradient=float(m.action.weight.grad.norm()),visual_gradient=float(m.visual.flat[1].weight.grad.norm())))
                    print(variant,seed,step,history[-1]["ordinary_action"],history[-1]["native_target"],flush=True)
            m.eval()
            # Fixed original demonstration validation; reporting only, never selects a checkpoint.
            checks=[]
            with torch.no_grad():
                for held in ordinary.held("validation",stride=31).split(64):
                    _,c,_,_=objectives(m,ordinary.batch(held,12,20),False);checks.append((len(held),float(c)))
            val=sum(n*v for n,v in checks)/sum(n for n,_ in checks)
            tmp=destination.with_suffix(".pt.part")
            torch.save(dict(config=vars(m.cfg),state={k:v.detach().cpu()for k,v in m.state_dict().items()}),tmp);tmp.replace(destination)
            atomic_json(info,dict(variant=variant,seed=seed,steps=steps,from_scratch=False,anchor=ANCHOR,
                    source_manifest=file_hash(root/"source_manifest.json"),source_trajectories=len(manifest["selected"]),
                    source_cases=len(bank.cases),source_frames=bank.size,ordinary_training_episodes=len(ordinary.design["train"]),
                    common_schedule=shared,updates=history,ordinary_validation_action_l1=val,
                    calibration_fork_plans=measured_fork_fit(m,teacher,bank),
                    checkpoint_sha256=file_hash(destination),trainable_parameters=sum(x.numel()for x in m.parameters()),
                    seconds=time.monotonic()-start,gpu_max_reserved=torch.cuda.max_memory_reserved()))
            print("checkpoint",destination.name,flush=True)
            del m,opt
            # The small original work disk holds only one model at a time. The HDD verifier creates
            # this acknowledgement only after it receives and hashes this exact immutable checkpoint.
            while not (root/"models"/f"{variant}_{seed}.archived").exists():time.sleep(1)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("--steps",type=int,default=1800)
    p.add_argument("--seeds",nargs="+",type=int,default=(11,22,33));p.add_argument("--variants",nargs="+",choices=("ordinary","corrected"),default=("ordinary","corrected"))
    a=p.parse_args();study(a.root,a.seeds,a.steps,a.variants)
