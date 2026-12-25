"""Online observation and destination-action adapter for tok7_lang_fixed10."""
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from transformers import Dinov2Model


class AnchorAssets:
    """Share the immutable image encoder, language surface, and motor model across clients."""

    def __init__(self, root=Path('/workspace/aktok'), device='cuda', load_vision=True):
        root = Path(root)
        run = 'tok7_lang_fixed10'
        checkpoint = root / 'tokenizer5' / run
        config = json.loads((checkpoint/'log.json').read_text())['cfg']
        if [config[k] for k in ('cuts','seg_len','decoder','lang','task_emb')] != ['fixed',10,'dest',1,0]:
            raise ValueError('Unexpected anchor architecture')
        os.environ.update(AKTOK_ROOT=str(root),RUN=run,USE_LANG='1',TASK_EMB='0',
                          DEC_LAYERS=str(config['dec_layers']))
        sys.path.insert(0,'/workspace/encoder')
        import tokenizer_train5 as legacy
        if legacy.TASK_EMB or not legacy.LANG or legacy.DEC_LAYERS!=config['dec_layers']:
            raise RuntimeError('Anchor architecture was imported with incompatible options')
        self.device = torch.device(device)
        self.alpha = float(config['alpha'])
        self.dim = legacy.D
        self.surface = legacy.Surface().to(device).eval()
        self.planner = legacy.Policy(self.dim).to(device).eval()
        self.decoder = legacy.DestDecoder().to(device).eval()
        load = dict(map_location=device,weights_only=True)
        policy = torch.load(checkpoint/'policy.pt',**load)
        self.planner.load_state_dict(policy['pol'],strict=False)
        self.decoder.load_state_dict(policy['dec'])
        self.surface.load_state_dict(torch.load(checkpoint/'model.pt',**load)['surf'])
        with np.load(checkpoint/'norm.npz') as data:
            self.xmean,self.xstd,self.amean,self.astd = [
                torch.from_numpy(data[k]).to(device) for k in ('x_mean','x_std','a_mean','a_std')]
        with np.load(root/'text_clip.npz') as data:
            self.words = torch.as_tensor(data['tokens'],device=device,dtype=torch.float32)
            self.wordmask = torch.as_tensor(data['mask'],device=device)
        def clean(s):
            return re.sub('[^a-z0-9 ]','',s.lower()).strip()
        self._clean = clean
        self.task_ids = {clean(v):int(k) for k,v in json.loads((root/'tasks.json').read_text()).items()}
        self.vision = None
        if load_vision:
            self.vision = Dinov2Model.from_pretrained('facebook/dinov2-base',local_files_only=True).to(device).eval()
        self.mean = torch.tensor([.485,.456,.406],device=device)[None,:,None,None]
        self.std = torch.tensor([.229,.224,.225],device=device)[None,:,None,None]

    def task_id(self, instruction):
        return self.task_ids[self._clean(instruction)]

    def state(self, task_id):
        return AnchorState(self,task_id)

    @torch.inference_mode(False)
    @torch.no_grad()
    def vision_batch(self, images):
        if len(images)==1:
            # Preserve the legacy CHW/singleton strides. Batched NHWC transfer can dispatch
            # a different BF16 convolution kernel even when its batch dimension is one.
            image=np.array(Image.fromarray(images[0]).resize((224,224),Image.Resampling.BICUBIC))
            x=torch.from_numpy(image).to(self.device).permute(2,0,1)[None].float()/255.0
            with torch.autocast(self.device.type,dtype=torch.bfloat16,enabled=self.device.type=='cuda'):
                h=self.vision(pixel_values=(x-self.mean)/self.std).last_hidden_state.float()
            grid=F.adaptive_avg_pool2d(h[:,1:].reshape(1,16,16,768).permute(0,3,1,2),4)
            return torch.cat([h[0,0],grid.permute(0,2,3,1).reshape(-1)])[None]
        pixels = np.stack([np.asarray(Image.fromarray(im).resize((224,224),Image.Resampling.BICUBIC)) for im in images])
        pixels = torch.as_tensor(pixels,device=self.device).permute(0,3,1,2).float()/255
        with torch.autocast(self.device.type,dtype=torch.bfloat16,enabled=self.device.type=='cuda'):
            h = self.vision(pixel_values=(pixels-self.mean)/self.std).last_hidden_state.float()
        grid = h[:,1:].reshape(len(h),16,16,768).permute(0,3,1,2)
        grid = F.adaptive_avg_pool2d(grid,4).permute(0,2,3,1).reshape(len(h),-1)
        return torch.cat([h[:,0],grid],dim=-1)

    @torch.inference_mode()
    def native_action(self, normalized):
        a = torch.as_tensor(normalized,device=self.device)*self.astd+self.amean
        a = a.detach().cpu().numpy().copy()
        a[...,:6] = np.clip(a[...,:6],-1,1)
        a[...,6] = np.where(a[...,6]>0,1.,-1.)
        if not np.isfinite(a).all() or a.shape[-1]!=7:
            raise ValueError('Invalid motor command')
        return a


class AnchorState:
    def __init__(self, assets, task_id):
        self.assets = assets
        self.task_id = int(task_id)
        self.task = torch.tensor([task_id],device=assets.device)
        self.encoded_inputs = []
        self.ema = self.z = None
        self.start = None
        self.completed = []

    @torch.inference_mode()
    def observe(self, features):
        a = self.assets
        self.ema = features if self.ema is None else a.alpha*features+(1-a.alpha)*self.ema
        self.encoded_inputs.append((self.ema-a.xmean)/a.xstd)
        x = torch.stack(self.encoded_inputs)[None]
        mask = torch.ones(x.shape[:2],device=a.device,dtype=torch.bool)
        self.z = a.surface(x,mask,words=a.words[self.task],wmask=a.wordmask[self.task])[0]
        return self.z[-1]

    @torch.inference_mode()
    def command(self, schedule_length=10):
        a = self.assets
        z = self.z
        t = len(z)-1
        opened = self.start is None
        if opened:
            if int(schedule_length)<1:
                raise ValueError('Chunk duration must be positive')
            self.length = int(schedule_length)
            u = z.new_zeros((1,len(self.completed)+1,2*a.dim))
            for k,(prior_start,token) in enumerate(self.completed):
                u[0,k,:a.dim] = prior_start
                u[0,k,a.dim:] = token
            self.token = a.planner(self.task,z[0][None],u)[0,-1]
            self.destination = z[-1]+self.token
            self.start = t
        age = t-self.start
        current = z[self.start:][None]
        pad = torch.zeros(current.shape[:2],device=a.device,dtype=torch.bool)
        action = a.decoder(current,self.destination[None],z[self.start][None],pad)[0,-1]
        info = dict(start=opened,age=age,score=0.,destination=self.destination,move=self.token)
        if age+1==self.length:
            self.completed.append((z[self.start],self.token))
            self.start = None
        return action,info
