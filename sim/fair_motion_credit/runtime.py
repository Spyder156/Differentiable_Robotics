"""Run a free causal return clock and decode only on its chosen renewals."""
from collections import deque
import numpy as np
import torch
from pixel_model import PixelActor, HISTORY, MAX_AGE, MIN_AGE, resize_rgb


class ReturnPolicy:
    def __init__(self,parent,observer,recipe,device='cuda',capture=False):
        self.capture=capture
        self.observer=observer.eval()
        self.motor=observer if recipe=='unified_binary' else parent.eval()
        self.device=device
        self.reset()

    def reset(self):
        self.memory=deque(maxlen=HISTORY)
        self.last=-1
        self.origin=None
        self.held=None

    @classmethod
    def load(cls,parent,checkpoint,device='cuda'):
        c=torch.load(checkpoint,map_location='cpu',weights_only=True)
        observer=PixelActor(c['mode']).to(device)
        observer.load_state_dict(c['state'])
        if not isinstance(parent,PixelActor):
            ck=torch.load(parent,map_location='cpu',weights_only=True)
            parent=PixelActor('fixed').to(device)
            parent.load_state_dict(ck['state'])
        return cls(parent,observer,c['recipe'],device)

    @torch.inference_mode()
    def step(self,front,wrist,q,prev,language,tick,force_start=None):
        assert tick==self.last+1
        self.last=tick
        im=[torch.as_tensor(resize_rgb(x),device=self.device)[None] for x in (front,wrist)]
        clock=self.observer.frame_tokens(*im)
        motor=self.motor.frame_tokens(*im) if self.motor is not self.observer else clock
        state=[x[0] for x in (*clock,*motor)]+[torch.as_tensor(x,device=self.device).float().clone() for x in (q,prev)]
        self.memory.append(state)
        history=[self.memory[0]]*(HISTORY-len(self.memory))+list(self.memory)
        fc,wc,fm,wm,qs,ps=[torch.stack(col)[None] for col in zip(*history)]
        lang=torch.as_tensor(language,device=self.device).float().reshape(1,512)
        h=self.observer.encode_tokens(fc,wc,qs,ps,lang)
        age=0 if self.origin is None else tick-self.origin
        score=None;surface={}
        if self.origin is None: launch=True
        elif force_start is not None:
            launch=bool(force_start)
            assert (not launch or MIN_AGE<=age<=MAX_AGE) and (launch or age<MAX_AGE)
        elif age<MIN_AGE:launch=False
        elif age==MAX_AGE:launch=True
        else:
            index=torch.tensor([[HISTORY-1]],device=self.device)
            hooks=[]
            if self.capture:
                def capture_path(module,args,out):surface['points']=(args[0][...,:out.shape[-1]]+out)[0,0].float()
                def capture_axis(module,args,out):surface['axis']=torch.nn.functional.normalize(out.float(),dim=-1)[0,0]
                hooks=[self.observer.path.register_forward_hook(capture_path),self.observer.direction.register_forward_hook(capture_axis)]
            try:score=float(self.observer.logit(h,index,torch.full_like(index,age),self.held[None])[0,0])
            finally:
                for hook in hooks:hook.remove()
            if self.capture:
                points=surface['points']
                norm=lambda v:torch.nn.functional.normalize(v,dim=-1,eps=1e-5)
                signal=norm(points[2]-points[1])-norm(points[1]-points[0]) if self.observer.mode=='turn' else norm(points[2])
                replay=float(np.sqrt(points.shape[-1])*torch.dot(signal,surface['axis'])+self.observer.offset+.2*(age-10))
                assert abs(replay-score)<3e-5
                surface={k:v.half().cpu().numpy().copy() for k,v in surface.items()}
                surface['replay']=replay
            launch=score>float(self.observer.threshold)
        if launch:
            motor_state=h if self.motor is self.observer else self.motor.encode_tokens(fm,wm,qs,ps,lang)
            self.held=self.motor.native(self.motor.forecasts(motor_state[:,-1]))[0]
            self.origin=tick
        phase=tick-self.origin
        ordered=self.held.cpu().numpy().copy()
        return ordered[phase].copy(),dict(start=launch,age=phase,pre_age=age,utility=score,
            threshold=float(self.observer.threshold),plan=ordered,proposal=ordered,surface=surface,state=h[0,-1].cpu().numpy().copy())
