"""Reuse the anchor's original DINO tokens in a frozen frame-encoder fusion policy."""
import argparse
from datetime import datetime,timezone
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import torch
from anchor import BASE,components
from model import FrameEncoder,load_encoder
from multichunk import Mixer
from train import read_episodes,objective,calibrate


class FrameFeatureAdapter:
    def __init__(self,encoder_study,source,device='cuda'):
        self.source=source;self.device=device;root=Path(encoder_study)
        if source=='relation':self.encoder=load_encoder(root/'models/relation_s11.pt',device)
        elif source=='pca_anchor':self.encoder=FrameEncoder(torch.load(root/'pca.pt',map_location='cpu',weights_only=True)).to(device).eval()
        else:raise ValueError(source)

    @torch.inference_mode()
    def __call__(self,unsmoothed_dino):
        x=torch.as_tensor(unsmoothed_dino,device=self.device,dtype=torch.float32)
        if x.shape[-1]!=13056:raise ValueError('Expected original DINO CLS + sixteen pooled patches, before EMA or standardization')
        return self.encoder(x) if self.source=='relation' else self.encoder.anchor(x)


def add_features(data,adapter):
    for e in data:
        with np.load(BASE.parent.parent/'frozen_feats'/e['file']) as f:x=np.concatenate([f['cls'],f['grid'].reshape(len(f['cls']),-1)],1)
        e['inertia']=torch.cat([adapter(p) for p in np.array_split(x,max(1,(len(x)+111)//112))]).half()


def run(study,root):
    torch.set_float32_matmul_precision('high');meta=json.loads((root/'cache/manifest.json').read_text());enc=json.loads((study/'freeze.json').read_text());out=study/'fusion_models';out.mkdir(exist_ok=True)
    protocol=dict(encoder='relation_s11',matched_control='pca_anchor',controller_seeds=[11,22,33],updates=600,batch=6,window=60,copies=3,methods=['geometry','free'],selection='Prespecified before seeing new encoder held-out readout table; exploratory full-stack transfer.',encoder_hash=enc['models']['relation_s11.pt'],pca_hash=enc['pca_sha256'],source_manifest_sha256=sha256((root/'cache/manifest.json').read_bytes()).hexdigest())
    if not (out/'plan.json').exists():(out/'plan.json').write_text(json.dumps(protocol,indent=2))
    elif json.loads((out/'plan.json').read_text())!=protocol:raise ValueError('Fusion plan changed')
    pol,dec=components('cuda');norm={k:torch.as_tensor(v,device='cuda') for k,v in dict(np.load(BASE/'norm.npz')).items()};hashes={}
    for source in ['relation','pca_anchor']:
        sub=out/source;sub.mkdir(exist_ok=True);adapter=FrameFeatureAdapter(study,source);train=read_episodes(root/'cache',meta['splits']['train']);val=read_episodes(root/'cache',meta['splits']['validation']);add_features(train,adapter);add_features(val,adapter)
        sample=torch.cat([e['inertia'][::7] for e in train]).float();mu=sample.mean(0);sd=sample.std(0).clamp_min(.01);del sample
        for seed in protocol['controller_seeds']:
            for mode in protocol['methods']:
                name=f'{mode}_s{seed}';dest=sub/f'{name}.pt'
                if not dest.exists():
                    torch.manual_seed(seed);model=Mixer(2304).cuda();model.imu_mean.copy_(mu);model.imu_std.copy_(sd);rng=np.random.default_rng(seed);opt=torch.optim.AdamW(model.parameters(),lr=.00025,weight_decay=.005);logs=[]
                    for step in range(1,601):
                        ee=[train[i] for i in rng.integers(len(train),size=6)];starts=[10*int(rng.integers((len(e['a'])-60)//10+1)) for e in ee];loss,stats=objective(model,pol,dec,ee,starts,60,mode,3,norm,np.random.default_rng(100000*seed+step));opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
                        if step%200==0:logs.append([step,*stats]);print(source,mode,seed,step,stats,flush=True)
                    threshold,cal=calibrate(model.eval(),val,mode);ck=dict(model=model.state_dict(),inertia_dim=2304,mode=mode,seed=seed,threshold=threshold,calibration=cal,visual_source=source,steps=600);tmp=dest.with_suffix('.part');torch.save(ck,tmp);tmp.replace(dest);dest.with_suffix('.json').write_text(json.dumps(dict(seed=seed,mode=mode,visual_source=source,threshold=threshold,calibration=cal,history=logs,sha256=sha256(dest.read_bytes()).hexdigest()),indent=2))
                hashes[source+'/'+dest.name]=sha256(dest.read_bytes()).hexdigest()
        del train,val,adapter
    dest=out/'freeze.json';tmp=dest.with_suffix('.part');tmp.write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),models=hashes,protocol=protocol),indent=2));tmp.replace(dest)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('encoder_study',type=Path);p.add_argument('action_study',type=Path);a=p.parse_args();run(a.encoder_study,a.action_study)
