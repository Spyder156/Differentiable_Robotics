"""Differentiate a learned visual world and check its recommendation against real physics."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from straight_model import World


def write(p,d):
    tmp=p.with_suffix('.part');tmp.write_text(json.dumps(d,indent=1,allow_nan=False));tmp.replace(p)


def spec(root):
    plan=dict(variants=['guarded_prediction','guarded_straight','paired_straight'],seeds=[11,22,33],radius=.27,updates=32,learning_rate=.018,
        start='Known exterior-camera history at ticks −12,−8,−4,0 and corresponding 12 executed controls. Trials are the already registered 66 unseen off-axis histories. Goal is an image, with no state or command metadata received by the planner.',
        task='Use the analytic gradient of a learned image-goal loss with respect to a continuous planar robot command, repeated for eight physical controls. Full range is a disk of radius .27. Starting from zero, take 32 Adam steps projected to this disk; retain the lowest model loss among 33 evaluated actions. Compare 33 gradient-free candidates from a fixed area-uniform golden-angle disk incl zero, and separately exhaustively score the sixteen native goal-producing actions. Candidate labels never enter gradient optimization.',
        primary='For two preselected goals per independent state (one .09 and one .27), execute the exact continuous proposal from each model seed 11 under gradient and search in a new native rollout. Compare terminal hand position in millimeters, within 3mm, relative to physically measured goal and actual hold; report zero-instruction-averaged differences with task-cluster intervals. The remaining goals and seeds support a secondary non-executed action-space diagnosis.',
        derivative='Compare the direction of the initial descent step to the true target command and to a separate physical central difference of the same image loss along x/y using the five registered cardinal calibration futures. Those extra physical futures never enter any optimization.',
        interpretation='Tests usefulness of differentiating through a world model. Closed-loop task completion and a mathematically differentiable physical scene are separate claims.',
        methods='Guarded prediction vs guarded temporal straightening on identical source demonstrations. Paired straight adds same-history native action outcomes at the seven source commands. All frozen worlds predate the new control roster.',
        goals='Index n mod 8 and 8+(3n+1) mod 8 where n is registered case order, frozen before gradient readout or native trials.')
    lock=root/'gradient_protocol.json'
    if lock.exists() and json.loads(lock.read_text())!=plan:raise ValueError('Protocol already registered')
    write(lock,plan)
    return plan


def pack(a,mu,sd):
    u=((a-mu)/sd).flatten(-2)
    return torch.cat([u,torch.ones_like(u[...,:1])],dim=-1)


def forward(net,z,h,xy,mu,sd):
    n=len(xy);actions=torch.cat([xy,xy.new_zeros(n,4),-xy.new_ones(n,1)],dim=1)
    a=pack(actions[:,None].expand(-1,4,-1),mu,sd);h=h.expand(n,-1,-1).reshape(n*17,-1).contiguous()
    y,h=net.advance(z.expand(n,-1,-1),a,h);y,_=net.advance(y,a,h)
    return y


def cosine(a,b):
    return torch.nn.functional.cosine_similarity(a,b,dim=-1,eps=1e-12)


def trial(net,hist,prev,measured,commands,stats,design):
    mu,sd=stats
    with torch.no_grad():
        z=net.encoder(hist);goals=net.encoder(measured);future=goals[5:];h=None
        history=pack(prev.reshape(3,4,7),mu,sd)
        for j in range(3):_,h=net.advance(z[j:j+1],history[j:j+1],h)
        h=h[None];z=z[-1:]
        # Native observed cardinal endpoints approximate the physical derivative
        # of the very same camera goal distance, centered around zero command.
        physical_loss=(goals[:5,None]-future[None]).square().mean((-2,-1))
        native_descent=torch.stack([physical_loss[2]-physical_loss[1],physical_loss[4]-physical_loss[3]],dim=-1)/.36
        choices=commands[5:,:2]
        enumerated=forward(net,z,h,choices,mu,sd)
        exact=(enumerated[:,None]-future[None]).square().mean((-2,-1)).argmin(0)
        j=torch.arange(1,33,device=z.device,dtype=z.dtype)
        phi=j*2.399963229728653
        probes=torch.cat([z.new_zeros(1,2),.27*((j-.5)/32).sqrt()[:,None]*torch.stack([phi.cos(),phi.sin()],-1)])
        random_cloud=forward(net,z,h,probes,mu,sd)
        costs=(random_cloud[:,None]-future[None]).square().mean((-2,-1))
        search=probes[costs.argmin(0)];search_cost=costs.amin(0)
    xy=torch.nn.Parameter(z.new_zeros(len(future),2));opt=torch.optim.Adam([xy],lr=design['learning_rate'])
    best=torch.full((len(future),),float('inf'),device=z.device);best_u=xy.detach().clone()
    first=None
    for step in range(design['updates']+1):
        estimate=forward(net,z,h,xy,mu,sd);loss=(estimate-future).square().mean((-2,-1))
        with torch.no_grad():
            improve=loss<best;best=torch.where(improve,loss,best);best_u=torch.where(improve[:,None],xy.detach(),best_u)
        if step==design['updates']:break
        opt.zero_grad();loss.sum().backward()
        if step==0:first=-xy.grad.detach().clone()
        opt.step()
        with torch.no_grad():xy.mul_(torch.clamp(.27/torch.linalg.norm(xy,dim=1,keepdim=True).clamp_min(1e-12),max=1.))
    def cpu(x):return x.detach().cpu().numpy().tolist()
    return dict(gradient=cpu(best_u),search=cpu(search),goal_commands=cpu(choices),enumerated=cpu(exact),model_gradient_cos_target=cpu(cosine(first,choices)),
                physical_gradient_cos_target=cpu(cosine(native_descent,choices)),model_cos_physical_gradient=cpu(cosine(first,native_descent)),
                modeled_loss_gradient=cpu(best),modeled_loss_search=cpu(search_cost))


def score(root):
    design=spec(root);out=root/'gradients';out.mkdir(exist_ok=True)
    roster=json.loads((root/'protocol.json').read_text())['cases'];source=root/'source'
    while not (root/'history.complete').exists() or not (root/'features.complete').exists():time.sleep(10)
    for seed in design['seeds']:
        for name in design['variants']:
            dest=out/f'{name}_{seed}.json'
            if dest.exists():continue
            path=source/('paired' if name=='paired_straight' else 'guarded/models')/(f'paired_{seed}.pt' if name=='paired_straight' else f'small_{name.split("_")[1]}_{seed}.pt')
            ck=torch.load(path,map_location='cuda',weights_only=True)
            net=World(False).cuda().eval();net.load_state_dict(ck['world']);net.requires_grad_(False)
            rows=[]
            for i,r in enumerate(roster):
                with np.load(root/'history'/(r['key']+'.npz')) as his,np.load(root/'features'/(r['key']+'.npz')) as obs:
                    def ct(v):return torch.as_tensor(v,dtype=torch.float32,device='cuda')
                    result=trial(net,ct(his['cells']),ct(his['actions']),ct(obs['targets'][:,1]),ct(obs['actions']),ck['action_norm'],design)
                rows.append(dict(key=r['key'],suite=r['suite'],task=r['task'],execute_goals=[i%8,8+(3*i+1)%8],**result))
            write(dest,dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),method=name,seed=seed,rows=rows))
            print('planned',name,seed,flush=True)
    (root/'gradients.complete').write_text('9 planners')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('phase',choices=['register','plan']);a=p.parse_args();torch.set_num_threads(1)
    (spec if a.phase=='register' else score)(a.root)
