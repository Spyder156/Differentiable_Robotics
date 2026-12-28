"""Strict standalone per-request terminal benefit regression without goal-pair ranking."""
from pathlib import Path
import sys,json,time
from hashlib import sha256
import torch,numpy as np
import outcome_credit as credit
import prospective_eval as prospective
import goal_query
from native_anchor import AnchorAssets
root=Path(sys.argv[1]);ident=Path(sys.argv[2]);out=root/'standalone';out.mkdir(exist_ok=True)
def train(x,y,v,vy,mode,seed,path):
    torch.manual_seed(seed);mu=x.mean((0,1));sd=x.std((0,1)).clamp_min(.005)
    flat=x[:,:,:-16].reshape(-1,32);mu[:-16]=flat.mean(0).repeat(16);sd[:-16]=flat.std(0).clamp_min(.005).repeat(16)
    x=(x-mu)/sd;v=(v-mu)/sd
    net=goal_query.Reader(x.shape[-1],mode).cuda();opt=torch.optim.AdamW(net.parameters(),lr=.001)
    best=float('inf')
    for step in range(450):
        ids=torch.randint(len(x),(48,),device='cuda')
        pred=credit.action_score(net,x[ids]);loss=(pred-y[ids]).square().mean();opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1);opt.step()
        if step%15==14:
            with torch.no_grad():vl=float((credit.action_score(net,v)-vy).square().mean())
            if vl<best:
                best=vl;torch.save(dict(model=net.state_dict(),mu=mu,sd=sd,step=step+1,val_loss=vl),path)
def main():
    assets=AnchorAssets()
    with np.load('/dev/shm/dec27_repr/projections.npz') as f:proj=[torch.as_tensor(f[k],device='cuda')for k in ['mu0','basis0','mu1','basis1']]
    x,ids,_=credit.gather(range(30),range(4),None,assets,proj);v,vi,_=credit.gather(range(30,38),range(4),None,assets,proj)
    target=lambda ids:torch.as_tensor(np.diff(credit.labels(ids),axis=1)[:,0].copy(),dtype=torch.float32,device='cuda')
    y=target(ids);vy=target(vi);modes=['query_geometry','query_scalar'];seeds=[11,22,33]
    for m in modes:
        for seed in seeds:train(x,y,v,vy,m,seed,out/f'{m}_{seed}.pt')
    (out/'freeze.json').write_text(json.dumps({p.name:sha256(p.read_bytes()).hexdigest()for p in out.glob('*.pt')},indent=2))
    folder=root/'prospective/prefixes'
    while len([p for p in folder.glob('*.npz')if not p.stem.endswith('_terminal')])<96:time.sleep(2)
    z,ids=prospective.new_inputs(sorted(p for p in folder.glob('*.npz')if not p.stem.endswith('_terminal')),assets,proj);arm={}
    for m in modes:
        sc=[];vs=[]
        for seed in seeds:
            p=out/f'{m}_{seed}.pt';s=credit.forecast(z,p,m);cal=credit.forecast(v,p,m);arm[f'standalone_{m}_full_{seed}']=prospective.emit(s,np.median(cal));sc.append(s);vs.append(cal)
        arm[f'standalone_{m}_full_ensemble']=prospective.emit(np.mean(sc,0),np.median(np.mean(vs,0)))
    (out/'issued_decisions.json').write_text(json.dumps(dict(ids=ids,arms=arm)))
    while len(list(folder.glob('*.json')))<96:time.sleep(2)
    link=out/'prefixes'
    if not link.exists():link.symlink_to(folder.resolve(),target_is_directory=True)
    prospective.OUT=out;prospective.analyze()
if __name__=='__main__':main()
