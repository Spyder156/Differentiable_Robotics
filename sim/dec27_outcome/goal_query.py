"""Learn goal-sensitive evidence without instruction-dependent target channel reordering."""
from pathlib import Path
import json,sys,time
import numpy as np
import torch
from torch import nn
import fit

BASE_BATCH=fit.batch
BASE_MODEL=fit.Model
MODES=['unordered_geometry','unordered_scalar','query_geometry','query_scalar']
def pack(rows,mode,device):
    (_,y,hit),m=BASE_BATCH(rows,'blind',device)
    vis=[(r['uv'].reshape(len(r['uv']),-1)/128 if mode.startswith('unordered') else r['dino'][:,32:].astype('f')) for r in rows]
    ab=np.repeat(np.stack([np.c_[v,r['q'],r['prev']] for v,r in zip(vis,rows)]),2,axis=0)
    cue=np.broadcast_to(m[:,3,None,None],(len(m),ab.shape[1],1))
    return (torch.as_tensor(np.concatenate([ab,cue],axis=-1),dtype=torch.float32,device=device),y,hit),m

class Reader(nn.Module):
    def __init__(self,d,mode):
        super().__init__()
        self.query=mode.startswith('query')
        self.head=BASE_MODEL(2*(16+(68 if self.query else 6)),mode.split('_')[1])
        if self.query:
            self.key=nn.Sequential(nn.Linear(32,48),nn.GELU(),nn.Linear(48,32))
            self.q=nn.Linear(1,64)
            coords=torch.stack(torch.meshgrid(torch.linspace(-1,1,4),torch.linspace(-1,1,4),indexing='ij'),-1).reshape(16,2)
            self.register_buffer('coords',coords)
    def forward(self,x):
        if self.query:
            tokens=x[:,:,:-16].reshape(*x.shape[:2],16,32)
            keys=self.key(tokens);queries=self.q(x[:,:,-1:]).reshape(*x.shape[:2],2,32)
            weights=(queries@keys.transpose(-1,-2)/3.).softmax(-1)
            vals=torch.cat([tokens,self.coords.expand(*tokens.shape[:2],-1,-1)],dim=-1)
            x=torch.cat([(weights@vals).flatten(-2),x[:,:,-16:]],dim=-1)
        return self.head(torch.cat([x,torch.diff(x,dim=1,prepend=x[:,:1])],dim=-1))

def dataset(folder,lo,hi):
    fs=sorted(p for p in (folder/'inputs').glob('*.npz') if lo<=int(p.stem[1:3])<hi)
    rows=fit.read(fs)
    for p,r in zip(fs,rows):
        with np.load(folder/'generic'/p.name) as f:r['dino']=f['dino']
    return rows

def train(root,train,val,mode):
    (x,y,hit),_=pack(train,mode,'cuda');(v,vy,vhit),_=pack(val,mode,'cuda')
    mu=x.mean((0,1));sd=x.std((0,1)).clamp_min(.003)
    # A shared normalization across positions preserves a patch's visual meaning.
    if mode.startswith('query'):
        flat=x[:,:,:-16].reshape(-1,32)
        mu[:-16]=flat.mean(0).repeat(16);sd[:-16]=flat.std(0).clamp_min(.003).repeat(16)
    torch.manual_seed(173);model=Reader(x.shape[-1],mode).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.001);best=float('inf')
    def loss(scores,logit,y,h):
        s=scores[:,:-4];target=y[:,8:];z=h[:,8:];active=target[::2].abs()>.28
        margin=(s[::2]-s[1::2])*target[::2].sign()
        pair=(nn.functional.softplus(-4*margin)*active).sum()/active.sum().clamp_min(1)
        return (s-target).square().mean()+.3*nn.functional.binary_cross_entropy_with_logits(logit[:,:-4],z)+.1*pair
    for step in range(750):
        base=torch.randint(len(x)//2,(20,),device='cuda')*2
        ids=torch.stack([base,base+1],dim=-1).flatten()
        a,b,_=model((x[ids]-mu)/sd);l=loss(a,b,y[ids],hit[ids]);opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
        if step%25==24:
            with torch.no_grad():
                s,o,_=model((v-mu)/sd);vl=float(loss(s,o,vy,vhit))
            if vl<best:
                best=vl;torch.save(dict(state=model.state_dict(),mean=mu,std=sd,val=vl,step=step+1),root/(mode+'.pt'))

if __name__=='__main__':
    root=Path(sys.argv[1]);fit.batch=pack;fit.Model=Reader
    tr=dataset(root,0,12);val=dataset(root,30,34)
    for mode in MODES:train(root,tr,val,mode)
    (root/'followup_frozen.json').write_text(json.dumps({m:__import__('hashlib').sha256((root/(m+'.pt')).read_bytes()).hexdigest() for m in MODES}))
    for cohort,folder,lo,hi,n in [('historical',root,38,46,96),('fresh',root/'extra',46,50,48)]:
        while len(list((folder/'inputs').glob('*.npz')))<n:time.sleep(3)
        test=dataset(folder,lo,hi);assert len(test)==n
        out={}
        for m in MODES:
            out[m]=fit.evaluate(root,m,test,'cuda')
            (root/(m+'_chronology.npz')).replace(folder/(m+'_'+cohort+'_chronology.npz'))
        (folder/('followup_'+cohort+'.json')).write_text(json.dumps(out,indent=2))
