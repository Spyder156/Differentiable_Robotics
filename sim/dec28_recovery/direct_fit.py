"""Fit an independently structured motor from native demonstrations and off-path expert queries."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from direct_model import features
from motor_policy import MotorController

def collect(root,split,noise):
    gen=np.random.default_rng(512);xs=[];ys=[];branches=[];times=[];lengths={}
    for path in sorted((root/'demos'/split).glob('*.npz')):
        with np.load(path) as f:
            if not int(f['success']):continue
            branch=int(f['replan']);a=f['action'];q=f['q'];prev=f['prev'];decision=f['decision_q'];tar=f['target_xy'];plate=f['plate'];n=len(q);lengths[branch]=n
            def add(states,y):
                xs.append(features(states,np.broadcast_to(decision,(n,8)),np.broadcast_to(tar,(n,2)),np.broadcast_to(plate,(n,3))))
                ys.append(y);branches.extend([branch]*n);times.extend(range(n))
            add(q,a)
            if noise:
                actor=MotorController(root/'source/affine.npz');actor.reset(decision,plate,tar,branch)
                perturb=q.copy();perturb[:,:3]+=gen.normal(0,.025,(n,3));target=[]
                for t in range(n):
                    # Let the teacher observe the original phase start and query its action off that path.
                    actor.step(q[t],prev[t],t);target.append(actor.step(perturb[t],prev[t],t))
                add(perturb,np.stack(target))
    return np.concatenate(xs),np.concatenate(ys),np.array(branches),np.array(times),[lengths[0],lengths[1]]

def main(root):
    X,Y,B,T,lengths=collect(root,'train',True);V,A,J,K,_=collect(root,'validation',False)
    torch.manual_seed(174);mean=X.mean(0);std=X.std(0).clip(.008)
    cv=lambda a:torch.as_tensor(a,device='cuda')
    x=cv(((X-mean)/std).astype('f'));y=cv(Y.astype('f'));b=cv(B);t=cv(T)
    v=cv(((V-mean)/std).astype('f'));a=cv(A.astype('f'));j=cv(J);k=cv(K)
    embed=nn.Embedding(2*max(lengths),32).cuda();net=nn.Sequential(nn.Linear(x.shape[1]+32,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,7)).cuda()
    opt=torch.optim.AdamW([*net.parameters(),*embed.parameters()],lr=.002)
    def pred(x,b,t):return net(torch.cat([x,embed(b*max(lengths)+t)],1))
    best=1e9
    for step in range(4001):
        ix=torch.randint(len(x),(512,),device='cuda')
        out=pred(x[ix],b[ix],t[ix]);loss=(out-y[ix]).square().mean();opt.zero_grad();loss.backward();opt.step()
        if step%200==0:
            with torch.no_grad():err=(pred(v,j,k).clamp(-1,1)-a).abs().mean(0).cpu().numpy()
            if err.mean()<best:
                best=err.mean();arr=dict(mean=mean,std=std,embed=embed.weight.detach().cpu().numpy().reshape(2,max(lengths),32),lengths=lengths)
                for i in range(3):arr['w'+str(i)]=net[2*i].weight.detach().cpu().numpy().T;arr['b'+str(i)]=net[2*i].bias.detach().cpu().numpy()
                np.savez(root/'direct.npz',**arr);(root/'direct.json').write_text(json.dumps(dict(step=step,train_examples=len(x),val_examples=len(v),per_axis_mae=err.tolist()),indent=2))
    print('Validation mean absolute error',best,flush=True);(root/'direct.complete').write_text(str(best))
if __name__=='__main__':
    import sys;main(Path(sys.argv[1]))
