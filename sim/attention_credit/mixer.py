"""Train a temporal coordinate system from paired terminal outcomes."""
import copy
import torch
from torch import nn
from torch.nn import functional as F

WIDTH=96

@torch.no_grad()
def camera_tokens(parent,rgb,goal):
    """Identical spatial extractor and time origin for each of the five observations."""
    b,t=rgb.shape[:2]
    x=rgb.permute(0,1,2,5,3,4).reshape(-1,3,64,64).float()/127.5-1
    visual=parent.visual(x).flatten(2).transpose(1,2).reshape(b,t,2,4,WIDTH)
    visual=visual+parent.region[None,None]+parent.time[-1]+parent.goal(goal)[:,None,None,None,:]
    return visual.mean((2,3))

class ReturnMixer(nn.Module):
    def __init__(self,parent,geometry):
        super().__init__()
        self.geometry=geometry
        self.mix=copy.deepcopy(parent.visual_mix)
        self.norm=copy.deepcopy(parent.visual_norm)
        self.sensor=nn.Linear(15,WIDTH,bias=False)
        self.sensor.weight.data.copy_(parent.robot.weight)
        self.output=nn.Sequential(nn.LayerNorm(WIDTH),nn.Linear(WIDTH+85,64),nn.SiLU(),nn.Linear(64,2))
        # The contextual variables are concatenated after normalization of the geometry.
        self.register_buffer("sensor_mean",torch.zeros(15));self.register_buffer("sensor_std",torch.ones(15))
        self.register_buffer("aux_mean",torch.zeros(85));self.register_buffer("aux_std",torch.ones(85))

    def set_stats(self,sensor,aux):
        self.sensor_mean.copy_(sensor.mean((0,1)))
        self.sensor_std.copy_(sensor.flatten(0,1).std(0).clamp_min(.005))
        self.aux_mean.copy_(aux.mean(0));self.aux_std.copy_(aux.std(0).clamp_min(.005))

    def path(self,visual,sensor):
        physical=self.sensor(((sensor-self.sensor_mean)/self.sensor_std).clamp(-6,6))
        x=visual+physical
        windows=torch.stack([x[:,i:i+3] for i in range(3)],dim=1).reshape(-1,3,WIDTH)
        keys=self.norm(windows)
        # All keys precede or coincide with this endpoint, including in interior windows.
        pooled=self.mix(keys[:,-1:],keys,keys,need_weights=False)[0][:,0]
        return (windows[:,-1]+pooled).reshape(len(x),3,WIDTH)

    def forward(self,visual,sensor,aux):
        z=self.path(visual,sensor)
        if self.geometry:
            tangent=F.normalize(z[:,1:]-z[:,:-1],dim=-1,eps=1e-5)
            representation=tangent[:,1]-tangent[:,0]
        else:representation=z[:,-1]
        represented=self.output[0](representation)
        context=((aux-self.aux_mean)/self.aux_std).clamp(-6,6)
        return self.output[1:](torch.cat((represented,context),dim=-1))
