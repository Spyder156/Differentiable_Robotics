"""Extract frozen exocentric embeddings for the independent probes and native assay."""
import json
import numpy as np
from PIL import Image
import torch
from camera import DATA, ROOT, MODES, SEEDS, Camera, Prefix, backbone, digest, shifted
from train_views import save_json


class FrozenCameras:
    def __init__(self):
        receipt=json.loads((ROOT/'freeze.json').read_text())
        if receipt['plan']!=digest(ROOT/'plan.json'):raise ValueError('Changed training protocol')
        base=backbone()
        self.models={'original192':Camera(base).cuda().eval()}
        for mode in MODES:
            for seed in SEEDS:
                name=f'{mode}_s{seed}';path=ROOT/'models'/f'{name}.pt'
                if digest(path)!=receipt['models'][name]:raise ValueError(name)
                ck=torch.load(path,map_location='cpu',weights_only=True)
                model=Camera(base).cuda().eval()
                model.load_state_dict(ck['vision']);self.models[name]=model
        self.prefix=Prefix(base)

    @torch.inference_mode()
    def __call__(self,rgb):
        parts=[]
        for k in range(0,len(rgb),32):
            batch=rgb[k:k+32]
            if batch.shape[1:3]!=(224,224):
                batch=np.stack([np.array(Image.fromarray(f).resize((224,224),Image.Resampling.BICUBIC)) for f in batch])
            h=self.prefix(batch)
            parts.append(torch.stack([m(h).half() for m in self.models.values()]).cpu().numpy())
        return np.concatenate(parts,axis=1)


def extract():
    cameras=FrozenCameras();save_json(ROOT/'methods.json',list(cameras.models))
    splits=json.loads((DATA/'multichunk/cache/manifest.json').read_text())['splits']
    frames=np.load(DATA/'frames224/all_img.npy',mmap_mode='r')
    offset={r['ep']:(r['start'],r['T']) for r in json.loads((DATA/'frames224/index.json').read_text())}
    identity=DATA/'grasp_branch/identity'
    for phase in ('train','validation','unseen'):
        out=ROOT/'encoded'/phase;out.mkdir(parents=True,exist_ok=True)
        for j,r in enumerate(splits[phase]):
            file=out/r['file']
            if file.exists():continue
            idx,n=offset[r['id']];images=frames[idx:idx+n]
            extra={}
            if phase=='unseen':
                with np.load(DATA/'inertia_relations/jitter/unseen'/r['file']) as p:
                    t,xy=p['t'],p['xy']
                noisy=np.stack([shifted(images[i],*shift) for i,shift in zip(t,xy)])
                allz=cameras(np.concatenate((images,noisy)))
                z=allz[:,:n];extra=dict(noisy=allz[:,n:],t=t,xy=xy)
            else:z=cameras(images)
            tmp=file.with_suffix('.part')
            with tmp.open('wb') as stream:np.savez(stream,z=z,**extra)
            tmp.replace(file)
            if (j+1)%100==0:print('encoded camera demos',phase,j+1,len(splits[phase]),flush=True)
        split='test' if phase=='unseen' else phase
        tf=ROOT/'twin'/split;tf.mkdir(parents=True,exist_ok=True)
        rr=[json.loads(line) for line in (identity/f'{split}.jsonl').read_text().splitlines()]
        for path in sorted({r['path'] for r in rr}):
            target=tf/(path.split('/')[-1]);tmp=target.with_suffix('.part')
            if target.exists():continue
            with np.load(identity/path) as f:z=cameras(f['rgb'])
            with tmp.open('wb') as stream:np.savez(stream,z=z)
            tmp.replace(target)
        save_json(out/'complete.json',dict(episodes=len(splits[phase]),methods=list(cameras.models),intervention='exterior camera only'))


if __name__=='__main__':extract()

