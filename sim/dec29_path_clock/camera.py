"""Same full-precision, frame-local encoder in source fitting and deployment."""
import json
import re
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from grasp_state import Features
from path_model import HISTORY, VISUAL

class Camera:
    def __init__(self):
        assets=Path('/workspace/aktok')
        self.device='cuda'
        self.camera=Features(assets/'encoder_v1c/encoder_v1c_step6000.pt', Path(__file__).with_name('dinov2_base_config.json')).to(self.device).eval()
        with np.load(assets/'text_clip.npz') as f:
            self.words=np.stack([t[m.astype(bool)].mean(0) for t,m in zip(f['tokens'],f['mask'])])
        self.ids={self.clean(v):int(k) for k,v in json.loads((assets/'tasks.json').read_text()).items()}
        self.mean=torch.tensor([.485,.456,.406],device=self.device)[None,:,None,None]
        self.std=torch.tensor([.229,.224,.225],device=self.device)[None,:,None,None]
        self.cache={}

    @staticmethod
    def clean(s):
        return re.sub('[^a-z0-9 ]','',s.lower()).strip()

    @torch.inference_mode()
    def encode(self, frames):
        images=list(frames)
        keys=[im.tobytes() for im in images]
        missing={k:im for k,im in zip(keys,images) if k not in self.cache}
        if len(self.cache)>512:
            self.cache.clear();missing=dict(zip(keys,images))
        if missing:
            # Fixed batch shape also makes feature-kernel selection independent of cache hits.
            ks=list(missing)
            for start in range(0,len(ks),8):
                batch=ks[start:start+8]
                im=[np.asarray(Image.fromarray(missing[k]).resize((224,224),Image.Resampling.BICUBIC)) for k in batch]
                im.extend([im[-1]]*(8-len(im)))
                x=torch.from_numpy(np.stack(im)).permute(0,3,1,2).contiguous().to(self.device).float()/255
                z=self.camera((x-self.mean)/self.std).cpu().numpy()
                if z.shape!=(8,VISUAL):raise ValueError(z.shape)
                self.cache.update({k:z[i].copy() for i,k in enumerate(batch)})
        return np.stack([self.cache[k] for k in keys])

    def prefix(self, images, robot, actions, plan, instruction):
        positions=np.asarray(robot,dtype='f');n=len(positions)
        last=np.asarray(actions,dtype='f').reshape(-1,7)
        if len(last)!=n-1 or n<1 or n>HISTORY:raise ValueError((n,last.shape))
        previous=np.concatenate([np.zeros((1,7),dtype='f'),last])
        x=np.concatenate([self.encode(images),positions,previous],axis=1)
        x=np.pad(x,((HISTORY-n,0),(0,0)),mode='edge')
        c=np.r_[self.words[self.ids[self.clean(instruction)]],plan.flatten()].astype('f')
        return x,c
