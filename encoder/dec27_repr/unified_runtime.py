"""Streaming inference for the four primary INERTIA arms and wider control."""
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from runtime import ReprMotor
from unified_model import UnifiedPolicy
from width import WidthPolicy


class UnifiedMotor(ReprMotor):
    def __init__(self,path,projection,language_npz,device='cuda'):
        self.device=torch.device(device);ck=torch.load(path,map_location=self.device,weights_only=True)
        self.source=ck['source'];self.norm=ck['norm'];self.wider='hidden' in ck
        if self.wider:
            self.clock='fixed';self.net=WidthPolicy(ck['mode'],ck['hidden'])
        else:
            assert ck['architecture'] in ('two_stage','single','distilled')
            self.clock=ck['clock'];self.net=UnifiedPolicy('two_stage' if ck['architecture']=='two_stage' else 'single',self.clock)
        self.net.to(self.device).load_state_dict(ck['weights']);self.net.eval()
        with np.load(projection) as f:self.proj={k:self.tensor(v) for k,v in f.items()}
        with np.load(language_npz) as f:self.language=self.tensor((f['tokens']*f['mask'][:,:,None]).sum(1)/f['mask'].sum(1)[:,None])

    def reset(self,task_id):
        super().reset(task_id);self.keys=[];self.values=[];self.mem=None;self.dest=None;self.age=0

    @torch.inference_mode()
    def step(self,visual,q,prev):
        if self.wider:return super().step(visual,q,np.zeros(7,dtype='float32'))
        x=self.tensor(visual).reshape(-1);k=2 if self.source=='inertia' else 0;n,d=(256,128) if k else (768,768)
        c=(x[:n]-self.proj['mu'+str(k)])@self.proj['basis'+str(k)]
        p=(x[n:].reshape(16,d)-self.proj['mu'+str(k+1)])@self.proj['basis'+str(k+1)]
        x=torch.cat([c[None],p],0).half().float()[None,None]
        q=(self.tensor(q).reshape(1,1,8)-self.norm['qm'])/self.norm['qs']
        y=self.step_projected(x,q)
        return (y[0,0]*self.norm['as']+self.norm['am']).clamp(-1,1).cpu().numpy()

    def step_projected(self,x,q):
        net=self.net;lang=net.lang(self.text)[:,None];query=net.robot(q)+lang+net.global_token(x[:,:,0])
        groups=x[:,:,1:].reshape(1,1,2,2,2,2,32).permute(0,1,2,4,3,5,6).reshape(1,1,4,128)
        toks=torch.cat([query[:,:,None],net.image(groups)+lang[:,:,None]],2)+net.spatial_pos
        convert=lambda v:v.reshape(1,-1,4,24).transpose(1,2)
        cap=1 if net.arch=='two_stage' else 10;self.keys=(self.keys+[convert(net.k(toks))])[-cap:];self.values=(self.values+[convert(net.v(toks))])[-cap:]
        lag=torch.arange(len(self.keys)-1,-1,-1,device=x.device).repeat_interleave(5)
        bias=net.relative[:,lag+9][None,:,None];r=F.scaled_dot_product_attention(convert(net.q(query)),torch.cat(self.keys,2),torch.cat(self.values,2),attn_mask=bias)
        h=net.norm(query+net.out(r.transpose(1,2).reshape(1,1,96)));h=net.norm(h+net.ff(h))
        if net.arch=='two_stage':h,self.mem=net.memory(h,self.mem)
        s=net.surface(h)
        if self.clock=='dense':
            point=net.plan(torch.cat([h,s],-1));return net.motor(torch.cat([h,s,point,x.new_zeros(1,1,1)],-1))
        if self.age==0:self.dest=net.plan(torch.cat([h,s],-1))
        y=net.motor(torch.cat([h,s,self.dest-s,x.new_full((1,1,1),self.age/9)],-1))
        self.age=(self.age+1)%10;return y

