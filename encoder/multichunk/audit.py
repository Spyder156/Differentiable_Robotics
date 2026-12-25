"""Check native action parity and direct boundary gradients on real training observations."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from anchor import BASE,components,next_move
from multichunk import DestinationController,Mixer,logits
from train import prior,read_episodes,sample,segment_costs,window_batch


def run(root):
    meta=json.loads((root/'cache/manifest.json').read_text());r=meta['splits']['train'][:6]
    data=read_episodes(root/'cache',r,True);pol,dec=components('cuda');stats={}
    norm={k:torch.tensor(v,device='cuda',dtype=torch.float32) for k,v in dict(np.load(BASE/'norm.npz')).items()}
    with torch.no_grad():
        scene=torch.stack([e['z'][0] for e in data]);K=len(data);n=torch.arange(K,device='cuda');U=scene.new_zeros(K,K-1,512)
        for i,e in enumerate(data):
            U[i,:i]=torch.cat((e['z'][:10*i:10],e['anchor'][:i]),-1)
        exact=torch.stack([next_move(pol,s,list(m[:i])) for i,(s,m) in enumerate(zip(scene,U))]);native=prior(pol,scene,U,n)
        stats['padded_planner_max_absolute_error']=float(abs(exact-native).max())
        controller=DestinationController(root/'models/anchor.pt');e=data[0];history=[];frame=[];errors=[];decisions=[]
        for t in range(35):
            z=e['z'][t]
            if t%10==0:
                if t:history.append(torch.cat((frame[0],move)))
                frame=[];move=next_move(pol,e['z'][0],history)
            frame.append(z);obs=torch.stack(frame)[None];ref=dec(obs,(frame[0]+move)[None],frame[0][None],torch.zeros(obs.shape[:2],device='cuda',dtype=torch.bool))[0,-1]
            prev=e['a'][t-1] if t else torch.zeros(7,device='cuda');action,info=controller.step(z,e['q'][t],prev);errors.append(float(abs(ref-action).max()));decisions.append(info['start'])
        stats['anchor_max_action_error']=max(errors);stats['anchor_first_launches']=np.flatnonzero(decisions).tolist()
    for folder in ['models','inertia_models']:
        for arm in ['geometry','free']:
            ck=torch.load(root/folder/f'{arm}_s11.pt',map_location='cuda',weights_only=True)
            m=Mixer(ck.get('inertia_dim',0)).cuda();m.load_state_dict(ck['model']);offset=[0]*len(data);L=60
            z,h,row,idx,a=window_batch(m,data,offset,L);s=m.scores(h,arm)[row,idx];rng=np.random.default_rng(918)
            ages,cuts=sample(s.detach().cpu().numpy(),arm,rng,3)
            _,cf=segment_costs(m,pol,dec,data,offset,z,h[row,idx],a,cuts,3,norm,rng,True)
            ss,tt,age,action_difference=cf;loss=(torch.sigmoid(logits(s[ss,tt],age))*action_difference).mean()
            params=[m.visual.weight,m.robot.weight,m.recurrent.weight_ih_l0,m.enrich[1].weight]
            if m.inertia_dim:params.extend([m.identity.weight,m.selector.weight])
            g=torch.autograd.grad(loss,params);names=['anchor_projection','proprio_previous_action','recurrent','enrichment']+(['inertia_projection','conditioned_selector'] if m.inertia_dim else [])
            norms={name:float(grad.norm()) for name,grad in zip(names,g)}
            if min(norms.values())<=0:raise ValueError(f'Disconnected gradient: {norms}')
            stats[f'{folder}_{arm}']=dict(counterfactuals=len(ss),mean_abs_action_loss_delta=float(action_difference.abs().mean()),pure_boundary_gradient_norm=norms)
    if stats['anchor_max_action_error']>1e-5 or stats['padded_planner_max_absolute_error']>1e-4:raise ValueError(stats)
    (root/'gradient_audit.json').write_text(json.dumps(stats,indent=2));print(json.dumps(stats),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(p.parse_args().root)
