"""Train visual heatmaps and a causal goal-conditioned boundary policy jointly."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from data import read_manifest
from landmarks import LandmarkNet, uv_from_maps
from policy import BranchPolicy, robot_channels
from relation import desired_object
from twin_gate import calibration, choose


def visual_edges(uv, confidence, instruction_colors, height, width):
    """Differentiable version of relation_features for a minibatch of paired goals."""
    b,t=uv.shape[:2];idx=torch.arange(b,device=uv.device)[:,None]
    ti=torch.arange(t,device=uv.device)[None,:];color=instruction_colors[:,None]
    obj=torch.stack((uv[idx,ti,color], uv[idx,ti,1-color]),2)
    hand=uv[:,:,2];scale=uv.new_tensor([width-1,height-1]);rel=(obj-hand[:,:,None])/scale
    parts=[rel.flatten(2),rel.norm(dim=-1),rel[:,:,0]-rel[:,:,1]]
    for lag in (2,5):
        old=(ti[0]-lag).clamp_min(0)
        hm=(hand-hand[:,old])/scale;om=(obj-obj[:,old])/scale
        residual=om-hm[:,:,None];dot=(om*hm[:,:,None]).sum(-1)
        parts.extend((residual.flatten(2),residual.norm(dim=-1),dot/(om.norm(dim=-1)*hm.norm(dim=-1)[:,:,None]+1e-5)))
    parts.append(torch.stack((confidence[idx,ti,color],confidence[idx,ti,1-color],confidence[:,:,2]),-1))
    return torch.cat(parts,-1)


class PixelGate(torch.nn.Module):
    def __init__(self, config, transform):
        super().__init__();self.tracker=LandmarkNet();self.policy=BranchPolicy(**config)
        for key,value in transform.items():self.register_buffer(key,value)

    def forward(self,rgb,proprio,action,physical,colors,goals):
        # A shared physical prefix has one RGB stream and two different goal tokens.
        b,t,h,w,_=rgb.shape
        frames=rgb.flatten(0,1).permute(0,3,1,2).float()/255
        logits=self.tracker(frames)
        points,conf=uv_from_maps(logits,(h,w))
        points=points.reshape(b,t,3,2);conf=conf.reshape(b,t,3)
        edges=visual_edges(points[physical],conf[physical],colors,h,w)
        visual=(((edges-self.vmean)@self.basis)/self.vsd).clamp(-8,8)
        robot=((robot_channels(proprio,action)-self.rmean)/self.rsd).clamp(-8,8)
        lengths=torch.full((len(goals),),t,device=goals.device,dtype=torch.long)
        score,_,aux=self.policy(visual,robot[physical],action[physical],lengths,goals)
        return score,aux,points


class PixelScorer:
    """Score a single online RGB / robot history with its three frozen seeds."""
    def __init__(self,directory,name,device='cuda'):
        self.models=[];self.device=device
        for seed in (11,22,33):
            ck=torch.load(Path(directory)/f'{name}_s{seed}.pt',map_location=device,weights_only=True)
            transform={k:ck['model'][k] for k in ('vmean','basis','vsd','rmean','rsd')}
            model=PixelGate(ck['config'],transform).to(device);model.load_state_dict(ck['model'])
            self.models.append(model.eval());self.goals=ck['goals']

    @torch.inference_mode()
    def score(self,rgb,proprio,prev_action,instruction):
        if not (len(rgb)==len(proprio)==len(prev_action)) or not len(rgb):raise ValueError('Expected aligned observed history')
        frames=torch.as_tensor(np.ascontiguousarray(rgb[-32:]),device=self.device)[None]
        sensors=[torch.as_tensor(x[-32:],device=self.device,dtype=torch.float32)[None] for x in (proprio,prev_action)]
        lookup=[torch.tensor([i],device=self.device) for i in (0,desired_object(instruction),self.goals.index(instruction))]
        return float(torch.stack([m(frames,*sensors,*lookup)[0] for m in self.models]).mean())


class Cohort:
    def __init__(self,root,split,goals,teacher=False):
        self.rows=read_manifest(root/f'{split}.jsonl');self.paths=sorted(set(r['path'] for r in self.rows));self.samples=[]
        self.goals=goals;self.by_path={p:[] for p in self.paths}
        for r in self.rows:self.by_path[r['path']].append(r)
        for p in self.paths:
            with np.load(root/p) as z:
                end=int(z['decision_idx'])+1
                if end!=32:raise ValueError('Expected 32-frame causal prefix')
                x=[z[k][:end] for k in ('rgb','proprio','prev_action')]
            if teacher:
                with np.load(root/'tracks'/Path(p).name) as z:x.append(z['uv'][:end])
            self.samples.append(x)

    def batch(self,index):
        tensors=[torch.as_tensor(np.stack(entry),device='cuda') for entry in zip(*(self.samples[i] for i in index))]
        tensors[1:]=[value.float() for value in tensors[1:]]
        rows=[];physical=[]
        for j,i in enumerate(index):
            group=self.by_path[self.paths[i]];rows.extend(group);physical.extend([j]*len(group))
        colors=[desired_object(r['instruction']) for r in rows];goals=[self.goals.index(r['instruction']) for r in rows]
        ids=[torch.tensor(arr,device='cuda') for arr in (physical,colors,goals)]
        return rows, (*tensors[:3],*ids), tensors[3] if len(tensors)>3 else None


def train_seed(model,cohort,seed,steps,frozen):
    model.cuda().train();model.tracker.requires_grad_(not frozen);torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    opt=torch.optim.AdamW([{'params':model.tracker.parameters(),'lr':.00003},{'params':model.policy.parameters(),'lr':.00015}],weight_decay=.001)
    diagnostic={}
    for step in range(steps):
        rows,batch,anchor=cohort.batch(rng.choice(len(cohort.paths),2,replace=False))
        scores,aux,points=model(*batch)
        advantage=scores.new_tensor([r['replan_success']-r['continue_success'] for r in rows]);ordered=advantage[:,None]>advantage[None,:]
        pairwise=F.softplus(-8*(scores[:,None]-scores[None,:])[ordered]).mean()
        spatial=F.smooth_l1_loss(points,anchor)
        loss=pairwise+.1*aux+.05*spatial
        if not torch.isfinite(loss):raise ValueError('Nonfinite joint pixel loss')
        if step==0 and not frozen:
            # Measure gradient of boundary credit alone, before either auxiliary loss.
            grad=torch.autograd.grad(pairwise,(model.tracker.coarse[0].weight,model.tracker.heat.weight),retain_graph=True)
            diagnostic['first_boundary_gradient_norm_stem_head']=[float(x.norm()) for x in grad]
            if min(diagnostic['first_boundary_gradient_norm_stem_head'])<=0:raise ValueError('Disconnected downstream gradient')
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
    diagnostic.update(final_pairwise=float(pairwise.detach()),final_anchor_px_loss=float(spatial.detach()),steps=steps)
    print('seed',seed,diagnostic,flush=True);return diagnostic


@torch.inference_mode()
def predict(models,cohort):
    result=[]
    for i in range(0,len(cohort.paths),2):
        rows,batch,_=cohort.batch(range(i,min(i+2,len(cohort.paths))))
        score=torch.stack([m(*batch)[0] for m in models]).mean(0)
        result.extend(dict(id=r['id'],score=float(s)) for r,s in zip(rows,score))
    return result


def save_rows(path,rows):
    tmp=path.with_suffix('.part');tmp.write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in rows));tmp.replace(path)


def run(root,steps):
    torch.backends.cuda.matmul.allow_tf32=True
    out=root/'pixel_to_turn';out.mkdir(exist_ok=True)
    for method,frozen in [('geometry',False),('geometry',True),('ranked',False),('ranked',True)]:
        name=f"pixel_{method}_{'frozen' if frozen else 'joint'}"
        base=root/'models' if method=='geometry' else root/'matched_ranking'
        seed_file=base/f'relation_{method}_both.pt'
        seed_ck=torch.load(seed_file,map_location='cpu',weights_only=True);meta=seed_ck['meta'];seeds=meta['seeds']
        tracker=torch.load(root/'models/landmarks.pt',map_location='cpu',weights_only=True)['model']
        train=Cohort(root,'train',meta['goals'],teacher=True);models=[]
        for i,seed in enumerate(seeds):
            model=PixelGate(meta['config'],seed_ck['transform']);target=out/f'{name}_s{seed}.pt'
            if target.exists():
                saved=torch.load(target,map_location='cpu',weights_only=True)
                if saved['steps']!=steps:raise ValueError('Fine-tuning budget changed')
                model.load_state_dict(saved['model'])
            else:
                model.tracker.load_state_dict(tracker);model.policy.load_state_dict(seed_ck['models'][i]);diag=train_seed(model,train,seed,steps,frozen)
                tmp=target.with_suffix('.part');torch.save(dict(model=model.state_dict(),steps=steps,goals=meta['goals'],config=meta['config'],diagnostic=diag),tmp);tmp.replace(target)
            models.append(model.cuda().eval())
        del train
        labels={}
        for split in ('validation','test'):
            labels[split]=predict(models,Cohort(root,split,meta['goals']))
            save_rows(out/f'{name}_{split}.jsonl',labels[split])
        cut=calibration(labels['validation'],.5)
        (out/f'{name}_threshold.json').write_text(json.dumps(cut,indent=2));save_rows(out/f'{name}_b50.jsonl',choose(labels['test'],cut))
        print('sealed',name,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--steps',type=int,default=96)
    args=p.parse_args();run(args.root,args.steps)
