"""Fit continuous and innovation-preserving clocks on the frozen released motor."""
from functools import partial
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from path_model import PathClock, VISUAL, SEEDS, HISTORY, fit, load_data, sha

ARMS={'raw_geometry':('raw','geometry'),'ema_geometry':('ema','geometry'),
      'adaptive_geometry':('adaptive','geometry'),'adaptive_direct':('adaptive','direct'),'trained_direct':('adaptive','direct')}


class VisualClock(PathClock):
    def __init__(self,context_size,style):
        super().__init__(context_size)
        self.style=style
        tick=torch.arange(HISTORY);lag=tick[:,None]-tick[None,:]
        weight=torch.where(lag>=0,.25*.75**lag.clamp_min(0),0.)
        weight[:,0]=.75**tick
        self.register_buffer('ema_kernel',weight)
        if style=='adaptive':
            # A common function across 16 patches, with a separate scene summary.
            self.patch_gain=nn.Sequential(nn.Linear(128+15,32),nn.GELU(),nn.Linear(32,128))
            self.scene_gain=nn.Sequential(nn.Linear(256+15,32),nn.GELU(),nn.Linear(32,256))
            for gate in (self.patch_gain,self.scene_gain):
                nn.init.zeros_(gate[-1].weight);nn.init.constant_(gate[-1].bias,-2)

    def forward(self,x,context,kind):
        if self.style=='raw':return super().forward(x,context,kind)
        visual=x[:,:,:VISUAL];sensors=x[:,:,VISUAL:]
        slow=self.ema_kernel@visual
        if self.style=='adaptive':
            diff=visual-slow
            scene=diff[:,:,:256];patches=diff[:,:,256:].reshape(*diff.shape[:2],16,128)
            gscene=self.scene_gain(torch.cat([scene,sensors],-1)).sigmoid()
            gs=self.patch_gain(torch.cat([patches,sensors[:,:,None].expand(-1,-1,16,-1)],-1)).sigmoid()
            slow=slow+torch.cat((gscene*scene,(gs*patches).flatten(-2)),-1)
        return super().forward(torch.cat([slow,sensors],-1),context,kind)


def train(root):
    torch.set_num_threads(3)
    data=load_data(root/'inputs.npz');assert set(data['split'])=={'train','val'}
    lock=dict(inputs=sha(root/'inputs.npz'),protocol=sha(root/'live_protocol.json'),models={},threshold={})
    for name,(style,kind) in ARMS.items():
        directory=root/'models'/name;directory.mkdir(exist_ok=True,parents=True)
        files=[]
        for seed in SEEDS:
            base=f'full_{kind}_{seed}_ordered1'
            if not (directory/(base+'.npz')).exists():
                fit(data,directory,'full',kind,seed,True,factory=partial(VisualClock,style=style),minimum_step=25 if name=='trained_direct' else 0)
            path=directory/(base+'.pt')
            files.append(sha(path))
        archive=[load_data(directory/f'full_{kind}_{s}_ordered1.npz') for s in SEEDS]
        scores=np.mean([a['score'] for a in archive],axis=0)
        lock['threshold'][name]=float(np.median(scores[archive[0]['src']]))
        lock['models'][name]=files
    (root/'fit_lock.json').write_text(json.dumps(lock,indent=2))


class Reader:
    def __init__(self,root):
        from camera import Camera
        self.camera=Camera();self.models={}
        self.lock=json.loads((root/'fit_lock.json').read_text())
        self.definitions=ARMS.copy()
        if (root/'utility_fit.json').is_file():
            extra=json.loads((root/'utility_fit.json').read_text())
            assert extra['utility_protocol']==sha(root/'utility_protocol.json')
            for k in ('geometry','direct'):self.definitions['utility_'+k]=('adaptive',k)
            for k in ('models','threshold'):self.lock[k].update(extra[k])
        for name,(style,kind) in self.definitions.items():
            ensemble=[]
            for seed,expected in zip(SEEDS,self.lock['models'][name]):
                file=root/'models'/name/f'full_{kind}_{seed}_ordered1.pt'
                assert sha(file)==expected
                ck=torch.load(file,map_location='cpu',weights_only=True)
                model=VisualClock(len(ck['cm']),style)
                model.load_state_dict(ck['weights'])
                ensemble.append((model.eval(),ck))
            self.models[name]=ensemble

    @torch.inference_mode()
    def score(self,images,robot,actions,plan,task,mode):
        x,c=self.camera.prefix(images,robot,actions,plan,task)
        x=torch.from_numpy(x)[None];c=torch.from_numpy(c)[None]
        values=[];turn=[]
        for net,ck in self.models[mode]:
            score,_,bend=net(((x-ck['mu'])/ck['sd']).clamp(-12,12),((c-ck['cm'])/ck['cs']).clamp(-12,12),self.definitions[mode][1])
            values.append(score.item());turn.append(bend.item())
        score=float(np.mean(values))
        return score,2 if score>self.lock['threshold'][mode] else 10,float(np.mean(turn))


if __name__=='__main__':
    import sys
    train(Path(sys.argv[1]))
