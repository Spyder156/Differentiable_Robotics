"""Matched regional visual histories for standalone native terminal-payoff prediction."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
from PIL import Image
import torch
ROOT=Path('/dev/shm/dec27_repr/fork');NATIVE=Path('/dev/shm/dec27_outcome');ID=Path('/workspace/aktok/grasp_branch/identity')
sys.path.insert(0,'/dev/shm/aktok_multichunk/code');sys.path.insert(0,'/workspace/aktok/grasp_branch/code')
from native_anchor import AnchorAssets
from grasp_state import Features
PROJ=Path('/dev/shm/dec27_repr/projections.npz')
CHECK=Path('/workspace/aktok/encoder_v1c/encoder_v1c_step6000.pt')


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def paths():
    return {'train':[ID/'prefixes'/f'i{i:03}_s{r:02}.npz' for i in range(30) for r in range(4)],'val':[ID/'prefixes'/f'i{i:03}_s{r:02}.npz' for i in range(30,38) for r in range(4)],'test':sorted(p for p in (NATIVE/'prospective/prefixes').glob('*.npz') if not p.stem.endswith('_terminal'))}
def shift(rgb,key):
    rng=np.random.default_rng(int.from_bytes(hashlib.sha256(('pixel-jitter/'+key).encode()).digest()[:8],'little'))
    out=[];xy=[]
    for im in rgb:
        h,w=im.shape[:2];dx,dy=[(0,1),(1,0),(0,-1),(-1,0)][rng.integers(4)]
        pad=np.pad(im,((1,1),(1,1),(0,0)),mode='reflect')
        out.append(pad[1-dy:1-dy+h,1-dx:1-dx+w]);xy.append([dx,dy])
    return np.stack(out),xy
def pixels(rgb):
    x=torch.tensor(np.stack([np.asarray(Image.fromarray(im).resize((224,224),Image.Resampling.BICUBIC)) for im in rgb]),device='cuda').permute(0,3,1,2).float()/255
    return (x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
def token_table(vis,proj,inertia):
    d=128 if inertia else 768;size=256 if inertia else 768;i=3 if inertia else 1
    x=vis[:,size:].reshape(-1,16,d)
    return (x-proj['mu'+str(i)])@proj['basis'+str(i)]
def join(tokens,proprio,cmd):
    cells=tokens.half().float().flatten(1);q=torch.as_tensor(proprio,device='cuda').float();p=torch.as_tensor(cmd,device='cuda').float()
    base=torch.cat([cells,q,p],-1)
    return torch.stack([torch.cat([base,base.new_full((len(q),1),g)],1) for g in [0.,1.]])


@torch.no_grad()
def main():
    ROOT.mkdir(exist_ok=True);pp=paths();assert [len(pp[k]) for k in ('train','val','test')]==[120,32,96]
    spec=dict(origin='Supplementary crossed visual comparison specified after the native prospective cohort had been generated. All goal-specific model estimates fit only original training and calibration layouts.',input_hashes={k:{p.name:sha(p) for p in pp[k]} for k in pp},projection=sha(PROJ),inertia=sha(CHECK),regions='16 native spatial cells,32 source-PCA coordinates each. Original v1c visual backbone frozen. EMA 0.25 on all 32 causal observed frames starting from frame zero, then reader sees frames 1,3,...31.',labels='Only individual request return(retry)-return(continue) MSE. Geometry oriented signed 2D turn, direct scalar from matched GRU. Two instructions per identical physical prefix. Source median threshold and fixed one-half exact query allocation, plus paired-goal deployment separately.',jitter='One pixel per frame chosen uniformly among four cardinal directions from deterministic prefix seed, reflected padding, before image resize; identical translated camera for both requested instructions. No change to proprioception, commands or physical outcome.',modes=['raw','ema','inertia'],seeds=[11,22,33])
    (ROOT/'design.json').write_text(json.dumps(spec,indent=2))
    assets=AnchorAssets();inertia=Features(CHECK).cuda().eval()
    with np.load(PROJ) as f:proj={k:torch.tensor(v,device='cuda') for k,v in f.items()}
    for split,group in pp.items():
        for perturb in (['clean','jitter'] if split=='test' else ['clean']):
            dest=ROOT/f'{split}_{perturb}.npz'
            if dest.exists():continue
            data={k:[] for k in spec['modes']};ids=[]
            for p in group:
                with np.load(p) as f:q=f['proprio'][1::2];prev=f['prev_action'][1::2];rgb=f['rgb']
                if perturb=='jitter':rgb,_=shift(rgb,p.stem)
                odd=token_table(assets.vision_batch(rgb[1::2]),proj,False);even=token_table(assets.vision_batch(rgb[::2]),proj,False)
                full=torch.stack([even,odd],1).flatten(0,1);smooth=[full[0]]
                for xx in full[1:]:smooth.append(.25*xx+.75*smooth[-1])
                with torch.autocast('cuda',dtype=torch.bfloat16):vector=inertia(pixels(rgb[1::2])).float()
                trained=token_table(vector,proj,True)
                for key,values in [('raw',odd),('ema',torch.stack(smooth)[1::2]),('inertia',trained)]:
                    data[key].append(join(values,q,prev).cpu().numpy())
                ids.extend([p.stem+'_white',p.stem+'_red'])
            np.savez_compressed(dest,ids=ids,**{k:np.concatenate(v,0) for k,v in data.items()})
            print(split,perturb,len(ids),flush=True)
if __name__=='__main__':main()

