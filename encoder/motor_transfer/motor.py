"""A shared destination and action-sequence motor head with live proprioceptive feedback."""
import torch
from torch import nn


class Motor(nn.Module):
    def __init__(self):
        super().__init__()
        self.task = nn.Embedding(10,24)
        self.visual = nn.Sequential(nn.LayerNorm(256),nn.Linear(256,96),nn.GELU())
        self.mix = nn.Sequential(nn.Linear(96+24+8+8+7,168),nn.LayerNorm(168),nn.GELU())
        self.history = nn.GRU(168,168,batch_first=True)
        self.plan = nn.Sequential(nn.Linear(168,192),nn.LayerNorm(192),nn.GELU(),nn.Linear(192,20*15+64))
        self.phase = nn.Embedding(20,16)
        self.feedback = nn.Sequential(nn.Linear(96+24+8+8+7+7+64+16,160),nn.LayerNorm(160),
                                      nn.GELU(),nn.Linear(160,96),nn.GELU(),nn.Linear(96,7))
        for name,width in [('q_mean',8),('q_std',8),('a_mean',7),('a_std',7)]:
            self.register_buffer(name,torch.ones(width) if name.endswith('std') else torch.zeros(width))

    def encode(self,z,q,prev,task):
        visual = self.visual(z)
        q = (q-self.q_mean)/self.q_std
        dq = torch.diff(q,dim=1,prepend=q[:,:1])
        word = self.task(task)[:,None].expand(-1,z.shape[1],-1)
        obs = self.mix(torch.cat([visual,q,dq,prev,word],-1))
        return self.history(obs)[0][:,-1]

    def predict(self,z,q,prev,task):
        plan = self.plan(self.encode(z,q,prev,task))
        steps = plan[:,:300].reshape(-1,20,15)
        return steps[:,:,:7], steps[:,:,7:]+((q[:,-1]-self.q_mean)/self.q_std)[:,None], plan[:,300:]

    def decode(self,plan,z,q,prev,task,age):
        action,pose,code = plan
        ids = torch.arange(z.shape[0],device=z.device)
        nominal = action[ids,age]
        q = (q-self.q_mean)/self.q_std
        err = (pose[ids,age]-q).clamp(-8,8)
        obs = torch.cat([self.visual(z),self.task(task),q,err,prev,nominal,code,self.phase(age)],-1)
        return nominal+self.feedback(obs)

    def native(self,pred):
        a = pred*self.a_std+self.a_mean
        arm = a[...,:6].clamp(-1,1)
        fingers = torch.where(pred[...,6:]>0,1.,-1.)
        return torch.cat([arm,fingers],-1)
