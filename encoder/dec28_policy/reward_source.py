"""Collect actual on-policy sensor histories, clock choices, sampled commands and native binary goals."""
import hashlib
import json
import tempfile
from pathlib import Path
import numpy as np
import torch
import native_engine as rt
from joint import System
from straight_runtime import VisualStream
from train_actor import ROOT,digest,atomic

TRAIN=[(s,t,i) for i in (1,4,16,32) for t in (1,7) for s in rt.SUITES[:3]]
VALID=[(s,6,i) for i in (14,35) for s in rt.SUITES[:3]]
TEST=[(s,t,i) for i in (19,44) for t in (3,8) for s in rt.SUITES]
SIGMA=np.array([.07,.07,.07,.03,.03,.03],np.float32)


class CaptureAssets(rt.Assets):
    def code(self,img,q,prev,task):
        key=hashlib.sha256(img.tobytes()).digest()
        if key not in self.cache:
            raw=self.only_pca.from_raw(self.vision.vision_batch([img])).half()
            mapped=self.stream.encoder(raw.float()).half().float()
            if len(self.cache)>1800:self.cache.clear()
            self.cache[key]=raw,mapped
        raw,mapped=self.cache[key];self.last_raw=raw[0].cpu().numpy().copy()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            return self.actor.observe(mapped[:,None],q[None,None],prev[None,None],self.lang[task:task+1])[0,0].float()


class ClockDraw:
    def __init__(self,key):
        seed=int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],'little')
        self.values=np.random.default_rng(seed).random(2048);self.tick=0
    def random(self):return self.values[self.tick]


class SampleEpisode(rt.Episode):
    def __init__(self,*args):
        super().__init__(*args)
        self.raw=[];self.sampled=[];self.noise=[];self.b.records[self.case]=self
        self.rng=ClockDraw(f'reward-clock-factor-v1/{self.case}/{self.b.seed}/{self.b.repeat//2}')
        stream=f'reward-motor-factor-v1/{self.case}/{self.b.seed}/{self.b.repeat%2}'
        self.draw=np.random.default_rng(int.from_bytes(hashlib.sha256(stream.encode()).digest()[:8],'little'))

    def action(self,obs):
        self.rng.tick=len(self.a)
        out=super().action(obs);self.raw.append(self.b.last_raw);a=out.copy()
        epsilon=self.draw.standard_normal(6).astype('float32');self.noise.append(epsilon)
        u=(a[:6]+epsilon*SIGMA).astype('float32')
        self.sampled.append(u);a[:6]=np.clip(u,-1,1);self.a[-1]=a
        return a


def assign(root,b,net,weight,protocol):
    b.actor=net.actor;b.stream.encoder=net.image;b.ck=weight
    b.spec_hash=hashlib.sha256((b.spec_hash+weight+digest(protocol)+digest(Path(__file__).with_name('REWARD_PAIRING.md'))+digest(Path(__file__))).encode()).hexdigest()


def collect(root,seed,native):
    directory=root/'reward/source'/str(seed);directory.mkdir(parents=True,exist_ok=True)
    wk=root/'reward/transient';wk.mkdir(parents=True,exist_ok=True)
    prior=root/'joint'/f'joint_{seed}.pt';source=json.loads(prior.with_suffix('.json').read_text())
    if digest(prior)!=source['weights']:raise ValueError('Joint policy source')
    b=CaptureAssets(root,'straight',seed);b.only_pca=VisualStream(None,root/'data/projections.npz','cuda')
    ck=torch.load(prior,weights_only=True);net=System('joint').cuda().eval();net.load_state_dict(ck['weights'])
    assign(root,b,net,source['weights'],Path(__file__).with_name('REWARD.md'))
    original=rt.Episode;rt.Episode=SampleEpisode
    try:
        for repeat in range(4):
            b.repeat=repeat
            todo=[c for c in TRAIN if not (directory/f'{c[0]}_{c[1]}_{c[2]}_r{repeat}.npz').exists()]
            for i in range(0,len(todo),4):
                cases=todo[i:i+4];b.records={}
                with tempfile.TemporaryDirectory(dir=wk) as tmp:
                    dest=Path(tmp);native.run(b,'signed',net.clock,ck['threshold'],source['weights'],cases,dest,repeat=repeat,stochastic=True)
                    for c in cases:
                        name=f'{c[0]}_{c[1]}_{c[2]}_r{repeat}.npz';ep=b.records[c]
                        with np.load(dest/name,allow_pickle=False) as x:
                            fields={k:x[k] for k in ('suite','task','init','seed','steps','success','actor','clock','policy_lock','camera','reset','q','calls','hazards','applied','proposed','frames','rgb')}
                        u=np.stack(ep.sampled)
                        if not np.array_equal(np.clip(u,-1,1),fields['applied'][:,:6]):raise ValueError('Sampled action not applied')
                        raw=np.stack(ep.raw);path=directory/name;temp=path.with_suffix('.part')
                        if raw.shape!=(int(fields['steps']),17,32):raise ValueError('Incomplete on-policy images')
                        with temp.open('wb') as h:np.savez_compressed(h,**fields,raw=raw,sampled=u,lang=ep.task,repeat=repeat,clock_uniform=ep.rng.values[:len(raw)],arm_noise=np.stack(ep.noise))
                        temp.replace(path)
                del b.records
    finally:rt.Episode=original


if __name__=='__main__':
    native=rt.Native(ROOT,18820)
    try:
        for seed in (11,22):collect(ROOT,seed,native)
    finally:native.close()
