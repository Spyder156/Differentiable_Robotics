"""Paired online LIBERO check of causal one-cut controllers. Uses the existing simulator."""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from transformers import Dinov2Model
from boundary_comparison import Controller, causal_hazard
from sim_client import Sim


@torch.inference_mode()
def run(args):
    root = Path('/workspace/aktok')
    modes = ('midpoint', 'causal_detached', 'causal_credit')
    if args.force_mid_credit:
        modes = ('credit_at_midpoint',)
    controllers = {}
    for mode in modes:
        m = Controller(13056).cuda().eval()
        weights = 'causal_credit' if mode == 'credit_at_midpoint' else mode
        m.load_state_dict(torch.load(args.models/f'{args.seed}_{weights}.pt', weights_only=True))
        controllers[mode] = m
    enc = Dinov2Model.from_pretrained('facebook/dinov2-base', local_files_only=True).cuda().eval()
    def tensor(x):
        return torch.as_tensor(x, device='cuda', dtype=torch.float32)
    mean = tensor([0.485,0.456,0.406])[:,None,None]
    std = tensor([0.229,0.224,0.225])[:,None,None]
    with np.load(root/'tokenizer6/tok8_fixed25/norm.npz') as f:
        norm = {k:tensor(f[k]) for k in f}
    with np.load(root/'text_clip.npz') as f:
        words = tensor(f['tokens'])
        mask = tensor(f['mask'])
        lang = (words*mask[...,None]).sum(1)/mask.sum(1,keepdim=True)
    def clean(s):
        return re.sub('[^a-z0-9 ]','',s.lower()).strip()
    tasks = {clean(v):int(k) for k,v in json.loads((root/'tasks.json').read_text()).items()}
    def feature(image):
        x = np.array(Image.fromarray(image).resize((224,224),Image.Resampling.BICUBIC))
        image = (tensor(x).permute(2,0,1)/255-mean)/std
        with torch.autocast('cuda',dtype=torch.bfloat16):
            h = enc(pixel_values=image[None]).last_hidden_state.float()
        grid = F.adaptive_avg_pool2d(h[:,1:].reshape(1,16,16,768).permute(0,3,1,2),4)
        return torch.cat([h[0,0],grid.permute(0,2,3,1).flatten()])
    rows = []
    if args.out.exists():
        rows = json.loads(args.out.read_text())
    done = {(r['suite'],r['task'],r['init'],r['mode']) for r in rows}
    sim = Sim(port=args.port,log=f'/workspace/sim/server_{args.port}.log')
    try:
        for suite in ('spatial','object','goal'):
            for task in args.tasks:
                for init in range(args.inits):
                    for mode,m in controllers.items():
                        if (suite,task,init,mode) in done:
                            continue
                        r = sim.reset(suite,task,init)
                        text = m.text(lang[tasks[clean(r['task'])]])
                        smooth = hidden = None
                        moves = 0
                        for t in range(r['max_steps']):
                            f = feature(r['img'])
                            smooth = f if smooth is None else 0.25*f + 0.75*smooth
                            x = (smooth-norm['x_mean'])/norm['x_std']
                            h, hidden = m.temporal((m.visual(x)+text).tanh()[None,None],hidden)
                            current = m.norm(h[0,0])
                            phase = t % 32
                            if phase == 0:
                                history = []
                                survival = 1.
                                switched = False
                            history.append(current)
                            cut = False
                            if mode in ('midpoint', 'credit_at_midpoint'):
                                cut = phase == 16
                            elif 6 <= phase <= 26 and not switched:
                                hazard = causal_hazard(history[-7],history[-4],current)
                                survival *= 1 - float(hazard)
                                cut = survival <= 0.5 or phase == 26
                            if phase == 0 or cut:
                                dest = current + m.planner(current)
                                moves += 1
                                switched = cut
                            a = m.action(torch.cat([current,dest-current])) * norm['a_std'] + norm['a_mean']
                            act = a.cpu().numpy()
                            act[:6] = np.clip(act[:6],-1,1)
                            act[6] = 1 if act[6] > 0 else -1
                            r = sim.step(act)
                            if r['done']:
                                break
                        rows.append(dict(mode=mode,suite=suite,task=task,init=init,
                                         success=bool(r['success']),steps=t+1,moves=moves))
                        pending = args.out.with_suffix('.tmp')
                        pending.write_text(json.dumps(rows))
                        pending.replace(args.out)
                print(suite, task, 'completed', len(rows), flush=True)
    finally:
        sim.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seed',type=int,default=11)
    p.add_argument('--port',type=int,default=5933)
    p.add_argument('--tasks',type=int,nargs='+',default=[0,2,4,6,8])
    p.add_argument('--inits',type=int,default=2)
    p.add_argument('--force-mid-credit',action='store_true')
    run(p.parse_args())
