"""Train and deploy the previous project's causal DINO EMA with a matched, otherwise unchanged ACT."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import torch
import native_engine as rt
from train_actor import ROOT,atomic,digest,fit


def setup(root):
    exe=root/'ema';area=exe/'data';area.mkdir(parents=True,exist_ok=True)
    (exe/'models').mkdir(exist_ok=True)
    for name in ('episodes','design.json','text_clip.npz','projections.npz','tasks.json'):
        link=area/name
        if not link.exists():link.symlink_to(root/'data'/name,target_is_directory=name=='episodes')
    spl=json.loads((area/'design.json').read_text())['splits']
    alpha=float(json.loads(Path('/workspace/aktok/tokenizer5/tok7_lang_fixed10/log.json').read_text())['cfg']['alpha'])
    if alpha!=.25:raise ValueError('Original project EMA changed')
    target=area/'ema';target.mkdir(exist_ok=True);count=0
    for rows in spl.values():
        for row in rows:
            name=row['file'];out=target/name;count+=1
            if out.exists():continue
            with np.load(area/'episodes'/name) as f:raw=f['raw'].astype('float32')
            outv=raw.copy()
            for t in range(1,len(raw)):outv[t]=alpha*raw[t]+(1-alpha)*outv[t-1]
            if not np.array_equal(outv[0],raw[0]):raise ValueError('First-frame EMA reset failed')
            temp=out.with_suffix('.part')
            with temp.open('wb') as h:np.savez_compressed(h,v=outv.astype('float16'))
            temp.replace(out)
    if count!=1693 or len(list(target.glob('*.npz')))!=1693:raise ValueError('Missing source episodes')
    checks={}
    for split,rows in spl.items():
        name=rows[0]['file']
        with np.load(area/'episodes'/name) as source, np.load(target/name) as stored:
            raw=torch.as_tensor(source['raw'],dtype=torch.float32,device='cuda')
            moving=raw[0];stream=[moving.half()]
            for frame in raw[1:]:
                moving=alpha*frame+(1-alpha)*moving
                stream.append(moving.half())
            equal=np.array_equal(torch.stack(stream).cpu().numpy(),stored['v'])
            if not equal:raise ValueError('EMA training and streaming precision differ')
            checks[split]=dict(episode=name,frames=len(raw),all_cells_identical=equal)
    atomic(exe/'filter.json',dict(alpha=alpha,stream_checks=checks,mean_lag_controls=(1-alpha)/alpha,half_step_observations=3,ninety_percent_observations=9,
           recordings=count,training=1183,validation=131,unseen=379,reference=digest(Path('/workspace/aktok/tokenizer5/tok7_lang_fixed10/log.json')),
           protocol=digest(Path(__file__).with_name('EMA.md'))))
    return exe


class Sensory(rt.Assets):
    def code(self,img,q,prev,task):
        key=hashlib.sha256(img.tobytes()).digest()
        if key not in self.cache:
            if len(self.cache)>2400:self.cache.clear()
            self.cache[key]=self.stream.from_raw(self.vision.vision_batch([img])).float()
        raw=self.cache[key]
        self.episode.ema=raw if self.episode.ema is None else self.alpha*raw+(1-self.alpha)*self.episode.ema
        cells=self.episode.ema.half().float()
        with torch.autocast('cuda',dtype=torch.bfloat16):return self.actor.observe(cells[:,None],q[None,None],prev[None,None],self.lang[task:task+1])[0,0].float()


class SmoothEpisode(rt.Episode):
    def __init__(self,*args):super().__init__(*args);self.ema=None
    def action(self,obs):
        self.b.episode=self
        return super().action(obs)


def run(root):
    # These episode-specific EMA cells are computed once and shared across all motor seeds.
    os.environ.pop('AKTOK_STREAM_VISUAL', None)
    native_precision=torch.get_float32_matmul_precision()
    local=setup(root)
    for seed in (11,22,33):fit(local,'ema',seed,18000)
    torch.set_float32_matmul_precision(native_precision)
    rt.Episode=SmoothEpisode;native=rt.Native(root,18840)
    try:
        for seed in (11,22,33):
            b=Sensory(root,'dino',seed);p=local/'models'/f'ema_{seed}.pt';r=json.loads(p.with_suffix('.json').read_text())
            if digest(p)!=r['weight']:raise ValueError('EMA actor identity')
            b.actor.load_state_dict(torch.load(p,weights_only=True));b.ck=r['weight'];b.variant='ema';b.alpha=json.loads((local/'filter.json').read_text())['alpha']
            lock=root/'locks'/f'ema_{seed}.json';spec=dict(visual_source=b.spec_hash,weight=b.ck,
                  filter=digest(local/'filter.json'),native_matmul_precision=native_precision,source=digest(Path(__file__)),training=digest(Path(__file__).with_name('train_actor.py')))
            if lock.exists() and json.loads(lock.read_text())!=spec:raise ValueError('EMA deployment changed')
            atomic(lock,spec);b.spec_hash=digest(lock)
            native.run(b,'fixed',None,0.,'',rt.TEST,root/'native/ema'/f'ema_{seed}_fixed')
    finally:native.close()


if __name__=='__main__':run(ROOT)
