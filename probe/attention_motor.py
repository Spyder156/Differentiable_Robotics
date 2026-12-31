"""Refine an actual released ten-command OpenPI proposal using reusable causal attention."""
from pathlib import Path
import hashlib
import json
import numpy as np
import torch
from torch import nn

WIDTH=96

class Refiner(nn.Module):
    def __init__(self, passes=1, goal_conditioned=False):
        super().__init__()
        self.passes=passes
        self.goal_conditioned=goal_conditioned
        self.goal_index=None
        self.sentences=[]
        if goal_conditioned:
            self.goal=nn.Linear(512,WIDTH)
            self.register_buffer('goal_table',torch.zeros(40,512))
        self.visual=nn.Sequential(nn.Conv2d(3,24,5,3),nn.SiLU(),nn.Conv2d(24,48,3,2),nn.SiLU(),
                                  nn.Conv2d(48,WIDTH,3,2),nn.SiLU(),nn.AdaptiveAvgPool2d((2,2)))
        self.region=nn.Parameter(torch.randn(2,4,WIDTH)*.02)
        self.time=nn.Parameter(torch.randn(3,WIDTH)*.02)
        self.visual_mix=nn.MultiheadAttention(WIDTH,4,batch_first=True)
        self.visual_norm=nn.LayerNorm(WIDTH)
        self.robot=nn.Linear(15,WIDTH)
        self.command=nn.Linear(7,WIDTH)
        self.slot=nn.Parameter(torch.randn(10,WIDTH)*.02)
        self.sense=nn.MultiheadAttention(WIDTH,4,batch_first=True)
        self.sequence=nn.MultiheadAttention(WIDTH,4,batch_first=True)
        self.norms=nn.ModuleList(nn.LayerNorm(WIDTH) for _ in range(3))
        self.ff=nn.Sequential(nn.Linear(WIDTH,2*WIDTH),nn.GELU(),nn.Linear(2*WIDTH,WIDTH))
        self.write=nn.Linear(WIDTH,7)
        nn.init.zeros_(self.write.weight);nn.init.zeros_(self.write.bias)
        self.register_buffer('rm',torch.zeros(15));self.register_buffer('rs',torch.ones(15))
        self.register_buffer('causal',torch.ones(10,10,dtype=torch.bool).triu(1),persistent=False)
        times=torch.arange(3).repeat_interleave(8)
        self.register_buffer('obs_mask',times[None,:]>times[:,None],persistent=False)
        self.alpha=1.
        self.scales={}
    def set_goal(self,task_id):
        self.goal_index=int(task_id)
        if not 0<=self.goal_index<40:raise ValueError('Invalid public instruction index')
    def set_goal_text(self,instruction):
        canon=lambda s:' '.join(s.lower().replace('_',' ').split())
        self.set_goal([canon(s) for s in self.sentences].index(canon(instruction)))
    def observe(self,rgb,goal=None):
        b=len(rgb);x=rgb.permute(0,1,2,5,3,4).reshape(-1,3,64,64).float()/127.5-1.
        z=self.visual(x).flatten(2).transpose(1,2).reshape(b,3,2,4,WIDTH)
        z=z+self.region[None,None]+self.time[None,:,None,None]
        if self.goal_conditioned:
            if goal is None:
                if self.goal_index is None:raise ValueError('Set the instruction before inference')
                goal=self.goal_table[self.goal_index][None].expand(b,-1)
            z=z+self.goal(goal)[:,None,None,None,:]
        z=z.reshape(b,24,WIDTH)
        y=self.visual_norm(z)
        z=z+self.visual_mix(y,y,y,attn_mask=self.obs_mask,need_weights=False)[0]
        return z,z.reshape(b,3,8,WIDTH).mean(2)
    def start(self,rgb,robot,plan,goal=None):
        v,z=self.observe(rgb) if goal is None else self.observe(rgb,goal)
        q=self.robot(((robot-self.rm)/self.rs).clamp(-6,6))
        return torch.cat((v,q[:,None]),dim=1),z,self.slot[None].expand(len(plan),-1,-1)
    def advance(self,ctx,h,a):
        h=h+self.command(a)
        h=h+self.sense(self.norms[0](h),ctx,ctx,need_weights=False)[0]
        y=self.norms[1](h)
        h=h+self.sequence(y,y,y,attn_mask=self.causal,need_weights=False)[0]
        h=h+self.ff(self.norms[2](h))
        return h,a+.20*self.write(h).tanh()
    def forward(self,rgb,robot,plan,passes=None,goal=None):
        ctx,z,h=self.start(rgb,robot,plan,goal)
        proposals=[];states=[];a=plan
        for _ in range(self.passes if passes is None else passes):
            h,a=self.advance(ctx,h,a);proposals.append(a);states.append(h)
        return torch.stack(proposals,dim=1),torch.stack(states,dim=1),z
    @classmethod
    def load(cls,path,device='cpu'):
        path=Path(path);info=json.loads(path.with_suffix('.json').read_text())
        raw=path.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=info['sha256']:raise ValueError('Checkpoint hash mismatch')
        model=cls(info['passes'],goal_conditioned=bool(info.get('goal_conditioned'))).to(device)
        model.sentences=info.get('sentences',[])
        model.load_state_dict(torch.load(path,map_location=device,weights_only=True))
        model.scales={int(k):float(v['alpha']) for k,v in info['calibration'].items()}
        model.alpha=model.scales[model.passes]
        return model.eval()
    @torch.inference_mode()
    def infer(self,rgb,robot,plan,alpha=None,passes=None):
        device=self.rm.device;n=self.passes if passes is None else int(passes)
        if n not in (1,2):raise ValueError('Use one or two attention passes')
        x,r,a=[torch.as_tensor(u,device=device) for u in (rgb,robot,plan)]
        batched=x.ndim==6
        if not batched:x,r,a=x[None],r[None],a[None]
        preds,states,z=self(x,r.float(),a.float(),n)
        scale=self.scales.get(n,1.) if alpha is None else float(alpha)
        corrected=a+scale*(preds[:,-1]-a)
        values=dict(plan=a,corrected=corrected,h=states[:,-1],pass_h=states,z_obs=z,pass_actions=preds)
        return {k:(v if batched else v[0]).detach().cpu().numpy() for k,v in values.items()}
    def refine(self,rgb,robot,plan,alpha=None,passes=None):
        return self.infer(rgb,robot,plan,alpha,passes)['corrected']

    def inspect(self,rgb,robot,plan,passes=1):
        result=self.infer(rgb,robot,plan,passes=passes)
        return dict(mixed=result['z_obs'],**result)
    @torch.inference_mode()
    def begin(self,rgb,robot,plan,alpha=None):
        x,r,a=[torch.as_tensor(v,device=self.rm.device)[None] for v in (rgb,robot,plan)]
        a=a.float()
        ctx,z,h=self.start(x,r.float(),a)
        h,p=self.advance(ctx,h,a)
        value=a+(self.scales.get(1,1.) if alpha is None else float(alpha))*(p-a)
        return value[0].cpu().numpy(),dict(ctx=ctx,h=h,proposal=p,base=a,z_obs=z,owner=id(self))
    @torch.inference_mode()
    def finish(self,cache,alpha=None):
        if cache['owner']!=id(self):raise ValueError('Cache belongs to another refiner')
        _,p=self.advance(cache['ctx'],cache['h'],cache['proposal'])
        a=cache['base'];value=a+(self.scales.get(2,1.) if alpha is None else float(alpha))*(p-a)
        return value[0].cpu().numpy()
