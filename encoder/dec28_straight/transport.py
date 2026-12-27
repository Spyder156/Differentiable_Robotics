"""Two matched regional world models with cross-cell versus within-cell routing."""
import argparse
from pathlib import Path
import json,time
import torch
from torch import nn
from torch.nn import functional as F
from straight_model import World,curvature,guards
from guarded import moment_distance
from train import Episodes,atomic,sha,validate


class TransportWorld(World):
    def __init__(self,transport):
        super().__init__(False);self.transport=transport
        self.routing=nn.Sequential(nn.Linear(64,64),nn.GELU(),nn.Linear(64,16))
        nn.init.zeros_(self.routing[-1].weight);nn.init.zeros_(self.routing[-1].bias)
        axis=torch.arange(4);grid=torch.stack(torch.meshgrid(axis,axis,indexing='ij'),-1).reshape(-1,2)
        self.register_buffer('distance',(grid[:,None]-grid[None]).square().sum(2).float())
        self.register_buffer('index',torch.arange(16))
        self.blend=nn.Linear(64,1);nn.init.constant_(self.blend.bias,-.5)
        self.disable_transport=False

    def advance(self,z,actions,hidden):
        y,h=super().advance(z,actions,hidden);b=len(z);local=h.reshape(b,17,-1)[:,1:]
        logits=self.routing(local)-2.*self.distance
        w=logits.softmax(-1)
        if self.transport:
            moved=w@z[:,1:]
        else:
            # Same row weights, blend and parameters, but all 16 candidate banks at a
            # location are rotations of its own channels. Identity has the same prior.
            offset=(self.index[None,:]-self.index[:,None])%16
            chan=(torch.arange(32,device=z.device)[None,None,:]-offset[:,:,None])%32
            bank=z[:,1:,None,:].expand(-1,-1,16,-1).gather(3,chan.expand(b,-1,-1,-1))
            moved=(bank*w[:,:,:,None]).sum(2)
        gain=self.blend(local).sigmoid()
        update=torch.zeros_like(y[:,1:]) if self.disable_transport else gain*(moved-z[:,1:])
        return torch.cat([y[:,:1],y[:,1:]+update],1),h


@torch.no_grad()
def validate_transport(net,bank,sd):
    report=[];net.eval()
    for stride in (1,4):
        gen=torch.Generator(device='cuda').manual_seed(62791)
        out=[]
        for _ in range(30):
            x,a=bank.batch(gen,32,sd,stride)
            z=net.encoder(x);goal=x[:,4:,1:];p=net.predict(z,a)[:,:,1:,:32]
            base=x[:,3:4,1:];m=(goal-base).square().mean(-1)
            moving=m>=torch.quantile(m,.75,dim=-1,keepdim=True)
            def errors(pred):
                dist=(pred-goal).square().mean(-1)
                return [dist.mean(),dist[moving].mean()]
            net.disable_transport=True
            no=net.predict(z,a)[:,:,1:,:32]
            net.disable_transport=False
            shuffled=net.predict(z,a.roll(1,0))[:,:,1:,:32]
            out.append(torch.stack(errors(p)+errors(no)+errors(shuffled)+errors(base)).cpu())
        report.append(dict(stride=stride,metrics=torch.stack(out).mean(0).tolist()))
    net.train()
    return report


def run(root,data,steps):
    out=root/'transport';out.mkdir(exist_ok=True);models=out/'models';models.mkdir(exist_ok=True)
    splits=json.loads((data/'design.json').read_text())['splits'];spec=dict(steps=steps,width=32,seeds=[11,22,33],batch=32,input='Frame-local external source-PCA cells; control enters only the separate world predictor.',mechanisms=['Cross-site spatial transport between 16 cells','Matched row weights mixing rotated feature channels at the same site'],loss='Stopgrad JEPA plus future frozen-DINO patches at 3 horizons; regional prediction loss upweighted on measured local feature motion; both arms have identical signed global velocity and scene/velocity covariance preservation.',holdout='Task-excluded set scored only after checkpoint fixed; native interventions separately predeclared.',source=sha(data/'design.json'),implementation=sha(Path(__file__)))
    lock=out/'protocol.json'
    if lock.exists():assert json.loads(lock.read_text())==spec
    else:atomic(lock,spec)
    train=Episodes(data,splits['train']);valid=Episodes(data,splits['validation'])
    sd=(train.a.mean(0),train.a.std(0).clamp_min(.001))
    for seed in spec['seeds']:
        for name in ('transport','same_site'):
            stem=f'{name}_{seed}';ck=models/(stem+'.pt');receipt=models/(stem+'.json')
            if receipt.exists():assert json.loads(receipt.read_text())['sha256']==sha(ck);continue
            torch.manual_seed(seed);net=TransportWorld(name=='transport').cuda()
            opt=torch.optim.AdamW(net.parameters(),lr=.00035,weight_decay=.002)
            rng=torch.Generator(device='cuda').manual_seed(seed+701);history=[];t0=time.monotonic()
            for k in range(1,steps+1):
                x,a=train.batch(rng,32,sd);z=net.encoder(x);pred=net.predict(z,a)
                g=z[:,:,0,:32];ref=x[:,:,0];target=x[:,4:,1:]
                activity=(target-x[:,3:4,1:]).square().mean(-1).detach()
                importance=(1+activity/(activity.mean().clamp_min(.0001))).clamp(max=6)
                region=((pred[:,:,1:]-target).square().mean(-1)*importance).mean()/importance.mean()
                loss=F.mse_loss(pred,z[:,4:].detach())+region+.35*curvature(g)+guards(z,x)+.3*(moment_distance(g,ref)+moment_distance(g.diff(dim=1),ref.diff(dim=1)))
                if not torch.isfinite(loss):raise ValueError((stem,k))
                opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
                if k in (1,750,2500,steps):
                    rec=dict(step=k,source_validation=validate_transport(net,valid,sd),geometry=validate(net,valid,sd))
                    history.append(rec);print(stem,k,rec['source_validation'][0],flush=True)
            tmp=ck.with_suffix('.part');torch.save(dict(large=False,world=net.state_dict(),encoder=net.encoder.state_dict(),transport=name=='transport',action_norm=sd,stem=stem,protocol_sha=sha(lock)),tmp);tmp.replace(ck)
            atomic(receipt,dict(sha256=sha(ck),parameters=sum(p.numel() for p in net.parameters()),seconds=time.monotonic()-t0,history=history))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);ap.add_argument('data',type=Path);ap.add_argument('--steps',type=int,default=6000);args=ap.parse_args()
    torch.set_num_threads(2);torch.set_float32_matmul_precision('high');run(args.root,args.data,args.steps)

