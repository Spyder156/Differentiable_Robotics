"""Online camera-to-command deployment on fixed ten-command intervals."""
from pathlib import Path
import numpy as np
import torch
from model import Policy


class ReprMotor:
    def __init__(self,path,projection,language_npz,device='cuda'):
        self.device=torch.device(device);ck=torch.load(path,map_location=self.device,weights_only=True)
        self.source=ck['source'];self.net=Policy(ck['mode'],ck['width']).to(self.device)
        self.net.load_state_dict(ck['weights']);self.net.eval();self.norm=ck['norm']
        with np.load(projection) as f:self.proj={k:self.tensor(v) for k,v in f.items()}
        with np.load(language_npz) as f:self.language=self.tensor((f['tokens']*f['mask'][...,None]).sum(1)/f['mask'].sum(1)[:,None])

    def tensor(self,v):return torch.as_tensor(v,device=self.device,dtype=torch.float32)

    def reset(self,task_id):
        self.text=self.language[int(task_id):int(task_id)+1];self.state=None;self.previous_visual=None

    @torch.inference_mode()
    def step(self,visual,q,prev):
        x=self.tensor(visual).reshape(-1);k=2 if self.source=='inertia' else 0
        n,d=(256,128) if k else (768,768)
        c=(x[:n]-self.proj['mu'+str(k)])@self.proj['basis'+str(k)]
        p=(x[n:].reshape(16,d)-self.proj['mu'+str(k+1)])@self.proj['basis'+str(k+1)]
        x=torch.cat((c[None],p),0)[None].half().float()
        if self.source=='ema' and self.previous_visual is not None:x=.25*x+.75*self.previous_visual
        self.previous_visual=x
        q=(self.tensor(q).reshape(1,8)-self.norm['qm'])/self.norm['qs']
        a=(self.tensor(prev).reshape(1,7)-self.norm['am'])/self.norm['as']
        out,self.state=self.net.step(x,q,a,self.text,self.state)
        return (out[0]*self.norm['as']+self.norm['am']).clamp(-1,1).cpu().numpy()

