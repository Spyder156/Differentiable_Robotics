"""Distill supervised RGB landmarks into queries over a generic DINO patch grid."""
from pathlib import Path
import sys,json
import torch
from torch import nn
import numpy as np
import fit
class Ground(nn.Module):
    def __init__(self):
        super().__init__()
        self.feat=nn.Sequential(nn.Linear(66,80),nn.GELU(),nn.Linear(80,64),nn.GELU())
        self.score=nn.Linear(64,3);self.delta=nn.Linear(64,6)
        xy=torch.stack(torch.meshgrid(torch.arange(4)/4+.125,torch.arange(4)/4+.125,indexing='ij'),-1).flip(-1).reshape(16,2)
        self.register_buffer('xy',xy)
    def forward(self,z):
        shape=z.shape[:-1];z=z.flatten(0,-2);loc=z[:,32:].reshape(-1,16,32)
        x=self.feat(torch.cat([loc,z[:,:32,None].transpose(1,2).expand(-1,16,-1),self.xy.expand(len(z),-1,-1)],-1))
        a=self.score(x).softmax(dim=1);point=self.xy[None,:,None]+.2*self.delta(x).reshape(-1,16,3,2).tanh()
        return (a[...,None]*point).sum(1).reshape(*shape,3,2)

def dataset(folder,lo,hi):
    rows=[]
    for p in sorted((folder/'inputs').glob('*.npz')):
        if not lo<=int(p.stem[1:3])<hi:continue
        with np.load(p) as f:r={k:f[k] for k in f.files}
        with np.load(folder/'generic'/p.name) as f:r['dino']=f['dino'].astype('f')
        rows.append(r)
    return rows

def run(root):
    train=dataset(root,0,12);val=dataset(root,30,34)
    tensor=lambda rows,k:torch.from_numpy(np.concatenate([r[k]for r in rows])).cuda()
    x=tensor(train,'dino');u=tensor(train,'uv')/128;v=tensor(val,'dino');w=tensor(val,'uv')/128
    m=x.mean(0);s=x.std(0).clamp_min(.01);mp=x[:,32:].reshape(-1,32)
    m[32:]=mp.mean(0).repeat(16);s[32:]=mp.std(0).clamp_min(.01).repeat(16)
    torch.manual_seed(173);net=Ground().cuda();opt=torch.optim.AdamW(net.parameters(),lr=.002)
    best=float('inf')
    for step in range(1800):
        ix=torch.randint(len(x),(256,),device='cuda');out=net((x[ix]-m)/s);loss=nn.functional.smooth_l1_loss(out,u[ix],beta=.012)
        opt.zero_grad();loss.backward();opt.step()
        if step%50==49:
            with torch.no_grad():score=float((net((v-m)/s)-w).norm(dim=-1).mean())
            if score<best:
                best=score;torch.save(dict(state=net.state_dict(),m=m,s=s,step=step+1),root/'ground_reader.pt')
    ck=torch.load(root/'ground_reader.pt',weights_only=True);net.load_state_dict(ck['state']);stats={}
    for name,folder,lo,hi in [('initial',root,38,46),('fresh',root/'extra',46,50)]:
        rows=dataset(folder,lo,hi);errors=[]
        with torch.no_grad():
            for r in rows:
                new=net((torch.from_numpy(r['dino']).cuda()-m)/s).cpu().numpy()*128
                errors.append(np.linalg.norm(new-r['uv'],axis=-1));r['uv']=new
        rec={'median_teacher_error_px':np.median(np.concatenate(errors),axis=0).tolist()}
        for mode in ['geometry','scalar']:
            tmp=root/'ground_eval';tmp.mkdir(exist_ok=True)
            (tmp/(mode+'.pt')).write_bytes((root/(mode+'.pt')).read_bytes())
            rec[mode]=fit.evaluate(tmp,mode,rows,'cuda')
            (tmp/(mode+'_chronology.npz')).replace(folder/('ground_'+mode+'_'+name+'_chronology.npz'))
        stats[name]=rec
    (root/'grounding_results.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__':run(Path(sys.argv[1]))
