"""Incrementally evaluate the existing bidirectional-text, causal-frame teacher surface."""
import torch
from torch.nn import functional as F


def qkv(layer,x):
    y=layer.norm1(x);q,k,v=F.linear(y,layer.self_attn.in_proj_weight,layer.self_attn.in_proj_bias).chunk(3,-1)
    heads=layer.self_attn.num_heads
    def split(a):return a.view(a.shape[0],a.shape[1],heads,-1).transpose(1,2)
    return split(q),split(k),split(v)


def update(layer,x,q,k,v):
    attended=F.scaled_dot_product_attention(q,k,v,dropout_p=0)
    attended=attended.transpose(1,2).reshape_as(x)
    x=x+layer.self_attn.out_proj(attended)
    h=layer.linear2(layer.activation(layer.linear1(layer.norm2(x))))
    return x+h


class CachedTeacher:
    """Word prefix computed once; each current frame obtains all earlier keys and values."""
    def __init__(self,assets):
        self.assets=assets
        self.layers=assets.surface.mix.layers
        self.words={};self.periods=torch.tensor([32,64,128,256,512.],device=assets.device)
        for layer in self.layers:
            if layer.training or not layer.norm_first or layer.self_attn.bias_k is not None:
                raise ValueError('Expected frozen pre-normalized TransformerEncoderLayer')

    @torch.inference_mode()
    def text(self,task):
        if task not in self.words:
            a=self.assets;s=a.surface
            tokens=a.words[task][a.wordmask[task].bool()][None]
            x=s.txt(tokens)+s.txt_type
            history=[]
            for layer in self.layers:
                q,k,v=qkv(layer,x);history.append((k,v))
                x=update(layer,x,q,k,v)
            self.words[task]=history
        return self.words[task]

    def state(self,task):return CachedState(self,task)


class CachedState:
    def __init__(self,parent,task):
        self.parent=parent;self.task=task;self.ema=None;self.t=0
        self.used=0;self.capacity=0;self.cache=[]
        self.prefix=parent.text(task);self.grow(64)

    def grow(self,size):
        if size<=self.capacity:return
        values=[]
        for i,(kw,vw) in enumerate(self.prefix):
            shape=list(kw.shape);shape[2]+=size
            k=kw.new_empty(shape);v=vw.new_empty(shape);n=kw.shape[2]+self.used
            oldk,oldv=self.cache[i] if self.cache else (kw,vw)
            k[:,:,:n].copy_(oldk[:,:,:n]);v[:,:,:n].copy_(oldv[:,:,:n]);values.append((k,v))
        self.capacity=size;self.cache=values

    @torch.inference_mode()
    def observe(self,raw):
        a=self.parent.assets;s=a.surface
        self.ema=raw if self.ema is None else a.alpha*raw+(1-a.alpha)*self.ema
        angle=(2*torch.pi*self.t)/self.parent.periods
        pos=s.pos(torch.cat((angle.sin(),angle.cos())));x=(s.inp((self.ema-a.xmean)/a.xstd)+pos)[None,None]
        if self.used>=self.capacity:self.grow(2*self.capacity)
        for i,layer in enumerate(self.parent.layers):
            q,k,v=qkv(layer,x);cachek,cachev=self.cache[i]
            idx=self.prefix[i][0].shape[2]+self.used
            cachek[:,:,idx:idx+1].copy_(k);cachev[:,:,idx:idx+1].copy_(v)
            x=update(layer,x,q,cachek[:,:,:idx+1],cachev[:,:,:idx+1])
        self.used+=1;self.t+=1
        return s.out(x)[0,0]

