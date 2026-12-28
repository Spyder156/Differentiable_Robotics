"""Independent terminal-payoff regression using causal camera/robot inputs only."""
from pathlib import Path
from hashlib import sha256
import argparse,json,time
import numpy as np
import torch
from torch import nn
from PIL import Image
from transformers import Dinov2Model
from torch.nn import functional as F
from straight_runtime import VisualStream
from grasp_state import Features as InertiaBackbone

class Features:
    def __init__(self,root):
        self.dino=Dinov2Model.from_pretrained('facebook/dinov2-base',local_files_only=True).cuda().eval()
        self.mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None];self.std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
        paths=root/'gate_sources';self.streams={'raw':VisualStream(None,paths/'projections.npz')}
        for short,name in [('prediction','small_prediction_11.pt'),('straight','small_straight_11.pt'),('guard_prediction','guard_prediction.pt'),('guard_straight','guard_straight.pt')]:
            if (paths/name).exists():self.streams[short]=VisualStream(paths/name,paths/'projections.npz')
        self.inertia=InertiaBackbone(Path('/workspace/aktok/encoder_v1c/encoder_v1c_step6000.pt')).cuda().eval()
        self.vproj=VisualStream(None,paths/'projections.npz',source='inertia')
        for s in self.streams.values():
            if s.encoder:s.encoder.eval()
    @torch.inference_mode()
    def __call__(self,frames):
        im=np.stack([np.asarray(Image.fromarray(f).resize((224,224),Image.Resampling.BICUBIC)) for f in frames])
        x=torch.as_tensor(im,device='cuda').permute(0,3,1,2).float()/255
        with torch.autocast('cuda',dtype=torch.bfloat16):h=self.dino(pixel_values=(x-self.mean)/self.std).last_hidden_state.float()
        grid=F.adaptive_avg_pool2d(h[:,1:].reshape(len(h),16,16,768).permute(0,3,1,2),4).permute(0,2,3,1).flatten(1)
        vec=torch.cat([h[:,0],grid],dim=1);raw=self.streams['raw'].from_raw(vec)
        output={k:s.from_cells(raw).half().cpu().numpy() for k,s in self.streams.items()}
        ema=[];state=raw[0]
        for z in raw:state=.25*z+.75*state;ema.append(state)
        output['ema']=torch.stack(ema).half().cpu().numpy()
        with torch.autocast('cuda',dtype=torch.bfloat16):v1=self.inertia((x-self.mean)/self.std).float()
        output['inertia']=self.vproj.from_raw(v1).half().cpu().numpy()
        return output

class Gate(nn.Module):
    def __init__(self,kind):
        super().__init__();self.kind=kind
        self.key=nn.Sequential(nn.Linear(32,48),nn.GELU(),nn.Linear(48,32));self.query=nn.Linear(1,64)
        self.register_buffer('coords',torch.stack(torch.meshgrid(torch.linspace(-1,1,4),torch.linspace(-1,1,4),indexing='ij'),-1).reshape(16,2))
        self.gru=nn.GRU(2*(68+32+16),48,batch_first=True);self.plane=nn.Linear(48,2);self.scalar=nn.Linear(48,1)
    def forward(self,x,trace=False):
        v=x[:,:,:544].reshape(*x.shape[:2],17,32);pat=v[:,:,1:];q=self.query(x[:,:,-1:]).reshape(*x.shape[:2],2,32)
        a=(q@self.key(pat).transpose(-1,-2)/3).softmax(-1)
        pts=(a@torch.cat([pat,self.coords.expand(*x.shape[:2],-1,-1)],-1)).flatten(2)
        f=torch.cat([pts,v[:,:,0],x[:,:,544:]],-1);h=self.gru(torch.cat([f,torch.diff(f,dim=1,prepend=f[:,:1])],-1))[0]
        p=self.plane(h);a=F.normalize(p[:,2:-2]-p[:,:-4],dim=-1,eps=.0001);b=F.normalize(p[:,4:]-p[:,2:-2],dim=-1,eps=.0001)
        signed=a[:,:,0]*b[:,:,1]-a[:,:,1]*b[:,:,0]
        score=signed if self.kind=='signed' else self.scalar(h[:,4:]).squeeze(-1).tanh()
        return (score,p) if trace else score

def extract(root,folder):
    feats=Features(root);out=folder/'features';out.mkdir(exist_ok=True)
    for path in sorted(folder.glob('*_prefix.npz')):
        p=out/path.name
        if p.exists():continue
        with np.load(path) as f:
            features=feats(f['rgb']);q=f['proprio'];a=f['prev_action']
        with p.with_suffix('.part').open('wb') as t:np.savez_compressed(t,**features,q=q,prev=a)
        p.with_suffix('.part').replace(p)

def read(folder,mode):
    xs=[];ys=[];ids=[]
    for path in sorted(folder.glob('g*.json')):
        r=json.loads(path.read_text());br={v['chosen']:v['success'] for v in r['branches']}
        with np.load(folder/'features'/(path.stem+'_prefix.npz')) as features:
            z=features['raw' if mode=='proprio' else mode][1::2].astype('f').reshape(16,-1)
            if mode=='proprio':z*=0
            q=features['q'][1::2];prev=features['prev'][1::2]
        for g in [0,1]:
            xs.append(np.c_[z,q,prev,np.full(len(q),g)]);ys.append([int(br[-1][g]),int(br[g][g])]);ids.append(path.stem+('_red' if g else '_white'))
    return torch.as_tensor(np.array(xs),device='cuda',dtype=torch.float32),np.asarray(ys),ids
def training(root):
    candidates=['raw','ema','inertia','prediction','straight','guard_prediction','guard_straight','proprio']
    folders=[root/'labels'/n for n in ['train','validation']]
    for p in folders:extract(root,p)
    with np.load(next((folders[0]/'features').glob('*.npz')))as first:modes=[m for m in candidates if m in first.files or m=='proprio']
    out=root/'gates';out.mkdir(exist_ok=True)
    meta={}
    for mode in modes:
        x,ret,_=read(folders[0],mode);v,vy,_=read(folders[1],mode)
        y=torch.as_tensor(ret[:,1]-ret[:,0],device='cuda',dtype=torch.float32);val=torch.as_tensor(vy[:,1]-vy[:,0],device='cuda',dtype=torch.float32)
        mu=x.mean((0,1));sd=x.std((0,1)).clamp_min(.005);pat=x[:,:,32:544].reshape(-1,32)
        mu[32:544]=pat.mean(0).repeat(16);sd[32:544]=pat.std(0).clamp_min(.005).repeat(16);x=(x-mu)/sd;v=(v-mu)/sd
        for kind in ['signed','scalar']:
            preds=[]
            for seed in [11,22,33]:
                torch.manual_seed(seed);net=Gate(kind).cuda();opt=torch.optim.AdamW(net.parameters(),lr=.001);best=100.
                dst=out/f'{mode}_{kind}_{seed}.pt'
                for step in range(450):
                    ix=torch.randint(len(x),(48,),device='cuda');s=net(x[ix])[:,-1];loss=(s-y[ix]).square().mean();opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1);opt.step()
                    if step%15==14:
                        with torch.no_grad():score=net(v)[:,-1];l=float((score-val).square().mean())
                        if l<best:
                            best=l;torch.save(dict(state=net.state_dict(),mean=mu,std=sd,step=step+1,validation_mse=l),dst);pred=score.cpu().numpy()
                preds.append(pred)
            for lab,sc in zip(['11','22','33','ensemble'],[*preds,np.mean(preds,0)]):
                thresholds=np.r_[np.nextafter(sc.min(),-np.inf),np.unique(sc),10.]
                def utility(th):
                    take=(sc>th).astype(int);return (vy[np.arange(len(take)),take]-.25*take).mean()
                th=max(thresholds,key=lambda a:(utility(a),a))
                meta[f'{mode}_{kind}_{lab}']=dict(utility_threshold=float(th),median=float(np.median(sc)),validation_n=len(sc))
    (out/'gate_lock.json').write_text(json.dumps(dict(modes=modes,rules=meta,weights={p.name:sha256(p.read_bytes()).hexdigest()for p in out.glob('*.pt')}),indent=2))
if __name__=='__main__':
    import sys;training(Path(sys.argv[1]))
