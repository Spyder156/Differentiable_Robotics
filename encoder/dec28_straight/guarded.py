"""Preserve visual and motion covariance while directly straightening adjacent velocities."""
import argparse,time
from pathlib import Path
import json
import torch
from torch.nn import functional as F
from train import Episodes,sha,atomic,validate
from straight_model import World,curvature,guards


def moment_distance(u,v):
    u=u.reshape(-1,u.shape[-1]);v=v.reshape(-1,v.shape[-1])
    u=u-u.mean(0);v=v-v.mean(0);a=u.T@u/len(u);b=v.T@v/len(v)
    scale=(a.diag().mean()+1.e-6)/(b.diag().mean()+1.e-6)
    ratio=(a/scale-b).square().sum()/b.square().sum().clamp_min(1.e-6)
    return ratio+.25*scale.log().square()


def train(root,base,seeds,steps,large):
    dest=root/'guarded';dest.mkdir(exist_ok=True);m=dest/'models';m.mkdir(exist_ok=True)
    spec=json.loads((base/'design.json').read_text())['splits'];b=Episodes(base,spec['train']);v=Episodes(base,spec['validation'])
    sd=(b.a.mean(0),b.a.std(0).clamp_min(.001))
    plan=dict(origin='Source validation only: initial .35 straightening with mild guards concentrated scene variance into fewer than two effective dimensions. Strong guards compare centered scene/velocity covariance against the corresponding frozen-DINO observations on identical source clips. No held-out result used.',steps=steps,batch=32,models=['prediction','straight'],seeds=[11,22,33],lambda_straight=.35,scale=.3,source_sha=sha(base/'design.json'),fit_sha=sha(Path(__file__)))
    f=dest/'protocol.json'
    if f.exists():assert json.loads(f.read_text())==plan
    else:atomic(f,plan)
    for seed in seeds:
        for name,weight in [('prediction',0.),('straight',.35)]:
            key=('large' if large else 'small')+'_'+name+'_'+str(seed);checkpoint=m/(key+'.pt');receipt=m/(key+'.json')
            if receipt.exists():assert sha(checkpoint)==json.loads(receipt.read_text())['sha256'];continue
            torch.manual_seed(seed);net=World(large).cuda();opt=torch.optim.AdamW(net.parameters(),lr=.00035,weight_decay=.002)
            rng=torch.Generator(device='cuda').manual_seed(seed+701);history=[];t0=time.monotonic()
            for k in range(1,steps+1):
                x,a=b.batch(rng,32,sd);z=net.encoder(x);pr=F.mse_loss(net.predict(z,a),z[:,4:].detach());g=z[:,:,0,:32];target=x[:,:,0];geo=curvature(g)
                moments=moment_distance(g,target)+moment_distance(g.diff(dim=1),target.diff(dim=1))
                loss=pr+weight*geo+guards(z,x)+.3*moments
                if not torch.isfinite(loss):raise ValueError((key,k))
                opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
                if k in (1,100,500,1500,3000,steps):
                    val=validate(net,v,sd);history.append(dict(step=k,pred=float(pr.detach()),curve=float(geo.detach()),moment=float(moments.detach()),val=val))
                    print(key,k,'source calibration',val[0]['mean'][:3],flush=True)
            tmp=checkpoint.with_suffix('.part');torch.save(dict(encoder=net.encoder.state_dict(),world=net.state_dict(),large=large,seed=seed,step=steps,action_norm=sd,straightness_weight=weight,protocol_sha=sha(f)),tmp);tmp.replace(checkpoint)
            atomic(receipt,dict(sha256=sha(checkpoint),history=history,seconds=time.monotonic()-t0))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('base',type=Path);p.add_argument('--large',action='store_true');p.add_argument('--seeds',nargs='+',type=int,default=[11,22,33]);p.add_argument('--steps',type=int,default=6000);a=p.parse_args();torch.set_num_threads(2);torch.set_float32_matmul_precision('high');train(a.root,a.base,a.seeds,a.steps,a.large)

