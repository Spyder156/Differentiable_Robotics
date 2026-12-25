"""Separate learned boundary credit, physical sensor timing and a hand-coded gripper clock."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from analytic_clock import from_actions
from anchor import BASE,components
from gripper_timing import episode_stats,reduce
from multichunk import Mixer
from offline import hard
from train import read_episodes,segment_costs


def delayed(x):
    t=(torch.arange(x.shape[1],device=x.device)-3).clamp_min(0)
    return x[:,t]


def summarize(records):
    total=sum(r['frames'] for r in records);events=[r['alignment'] for r in records if r['alignment'] is not None];result=reduce(events);result.update(action_mae=sum(r['frames']*r['error'] for r in records)/total,calls_per100=100*sum(r['calls'] for r in records)/total,
        events=sum(e['events'] for e in events),histogram={str(k):sum(r['hist'][k+6] for r in records)/sum(e['events'] for e in events) for k in range(-6,7)})
    return result


@torch.inference_mode()
def evaluate(ee,checkpoint,condition,pol,dec,norm,base,seed,family):
    ck=torch.load(checkpoint,map_location='cuda',weights_only=True);model=Mixer(ck.get('inertia_dim',0)).cuda().eval();model.load_state_dict(ck['model']);mode='geometry';rng=np.random.default_rng(368);result=defaultdict(list)
    for offset in range(0,len(ee),8):
        episodes=ee[offset:offset+8];z,q,a=[pad_sequence([e[k] for e in episodes],batch_first=True) for k in ('z','q','a')];v=pad_sequence([e['inertia'] for e in episodes],batch_first=True) if model.inertia_dim else None
        prev=F.pad(a[:,:-1],(0,0,1,0));h,_=model.sequence(z,q,prev,inertia=v);score=model.scores(h,mode).cpu().numpy();bias=ck['threshold'];cases={'normal':hard(score,mode,bias,'quota40')}
        if condition in ('trained','fixed'):cases['gripper_clock']=from_actions(a[:,:,6].cpu().numpy())
        if condition=='trained':
            for lag in ('command','fingers','both_gripper','vision')+(('inertia',) if model.inertia_dim else ()):
                q2=q.clone();p2=prev.clone();z2=z;v2=v
                if lag in ('command','both_gripper'):p2[:,:,6]=delayed(prev)[:,:,6]
                if lag in ('fingers','both_gripper'):q2[:,:,6:]=delayed(q)[:,:,6:]
                if lag=='vision':z2=delayed(z)
                if v is not None and lag in ('vision','inertia'):v2=delayed(v)
                h2,_=model.sequence(z2,q2,p2,inertia=v2);s2=model.scores(h2,mode).cpu().numpy();cases['lag3_'+lag]=hard(s2,mode,bias,'quota40')
        if condition=='fixed':cases={'gripper_clock':cases['gripper_clock'],'fixed10':hard(score,'fixed',0,'fixed10')}
        for name,cuts in cases.items():
            # Preserve real sensor input to the destination residual and action decoder.
            # Delays perturb only evidence used to time the next launch.
            costs,_=segment_costs(model,pol,dec,episodes,[0]*len(episodes),z,h,a,cuts,1,norm,rng,False);costs=costs.cpu().numpy()
            for i,e in enumerate(episodes):
                n=len(e['a']);starts=np.flatnonzero(cuts[i,:n]);duration=np.diff(np.r_[starts,n]);arm=dict(durations=duration.tolist());example=dict(task=e['task'],arms={'chosen':arm});actions=e['a'].cpu().numpy()
                al=episode_stats(example,'chosen',actions);events=np.flatnonzero((actions[1:,6]>0)!=(actions[:-1,6]>0))+1;events=events[(events>=5)&(events<n-5)]
                # Clamp only the wider peri-event display at the episode edges. The ±2 analysis has no padding.
                hist=[int(cuts[i,np.clip(events+k,0,n-1)].sum()) for k in range(-6,7)]
                result[name].append(dict(episode=e['id'],task=e['task'],frames=n,calls=len(starts),error=float(costs[i,:n].mean()),alignment=al,hist=hist))
    return {k:dict(summary=summarize(rr),episodes=rr) for k,rr in result.items()}


def main(root):
    meta=json.loads((root/'cache/manifest.json').read_text());pol,dec=components('cuda');norm={k:torch.as_tensor(v,device='cuda') for k,v in dict(np.load(BASE/'norm.npz')).items()};out=root/'ablations/results';out.mkdir(exist_ok=True,parents=True)
    for family in ('models','inertia_models'):
        fusion=family=='inertia_models';ee=read_episodes(root/'cache',meta['splits']['unseen'],fusion,min_length=1)
        for seed in (11,22,33):
            for condition in (('trained','initial','detached') if fusion else ('trained','fixed','initial','detached')):
                dest=out/f'{family}_{condition}_s{seed}.json'
                if dest.exists():continue
                folder=root/family if condition in ('trained','fixed') else root/'ablations'/family;stem='geometry' if condition=='trained' else condition;ck=folder/f'{stem}_s{seed}.pt'
                while not ck.exists():time.sleep(5)
                report=evaluate(ee,ck,condition,pol,dec,norm,root,seed,family);tmp=dest.with_suffix('.part');tmp.write_text(json.dumps(report,allow_nan=False));tmp.replace(dest);print('frozen replay',dest,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('base',type=Path);main(p.parse_args().base)
