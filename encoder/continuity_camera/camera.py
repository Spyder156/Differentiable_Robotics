"""Freeze the original eleven-block trunk; update the actual transformer tail and v1c heads."""
import hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from grasp_state import Features

def write(p,data):
    p=Path(p);tmp=p.with_suffix('.part');tmp.write_text(json.dumps(data,indent=1,allow_nan=False));tmp.replace(p)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        while k:=f.read(1<<20):h.update(k)
    return h.hexdigest()
def load_camera(root):
    return Features(root/'encoder_v1c_step6000.pt',root/'code/dinov2_base_config.json').cuda().eval()
class Tail(nn.Module):
    def __init__(self,net):
        super().__init__();self.block=net.backbone.encoder.layer[-1];self.norm=net.backbone.layernorm;self.cls=net.cls;self.grid=net.grid
    def forward(self,h):
        original=h.shape[:-2];x=h.reshape(-1,257,768);result=[]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            for part in x.split(56):
                n=len(part)
                if n<56:part=torch.cat([part,part[-1:].expand(56-n,-1,-1)])
                z=self.norm(self.block(part.float()))
                patch=F.adaptive_avg_pool2d(z[:,1:].reshape(-1,16,16,768).permute(0,3,1,2),4)
                glob=self.cls(z[:,0]);reg=self.grid(patch.permute(0,2,3,1).reshape(-1,16,768))
                result.append(torch.cat([glob,reg.flatten(1)],1)[:n].float())
        return torch.cat(result).reshape(*original,2304)
def shift(rgb,dy,dx):
    h,w=rgb.shape[:2];return rgb[(np.arange(h)-dy).clip(0,h-1)[:,None],(np.arange(w)-dx).clip(0,w-1)[None,:],:]
def direction(ep,t,part):
    h=hashlib.sha256(f'force-camera-nuisance/{part}/{ep}/{t}'.encode()).digest()
    return ((-1,0),(1,0),(0,1),(0,-1))[h[0]%4]
def split_task(idx):
    src={int(v[2]) for v in idx if v[0]==0}
    keep=sorted(src,key=lambda u:hashlib.sha256(f'force-camera-familiar/{u}'.encode()).digest())[:2]
    return [dict(part=('familiar' if int(ep) in keep else 'train') if sp==0 else 'validation' if sp==1 else 'withheld',task=int(t),ep=int(ep),start=int(st)) for sp,t,ep,st in idx]
class Captured(Exception):pass
@torch.inference_mode()
def cache(root):
    start=time.monotonic()
    while not (root/'env.ready').exists() or not (root/'encoder_v1c_step6000.pt').exists():time.sleep(3)
    net=load_camera(root);tail=Tail(net);where=Path('/tmp/continuity-camera-hidden');where.mkdir(exist_ok=True)
    mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None];std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    capture=[];armed=[True]
    def stop(m,args):
        if armed[0]:capture.append(args[0].detach().half());raise Captured()
    hook=tail.block.register_forward_pre_hook(stop);plan=[];stats={}
    for t in range(40):
        src=root/'shards'/f'task_{t}.npz'
        while not src.exists():time.sleep(2)
        # rsync renames a complete shard atomically. The source has 28 consecutive native frames.
        with np.load(src) as f:
            rgb=f['rgb'];decl=split_task(f['index']);base=f['z'];aux={k:f[k] for k in ('actions','prev','q','index')}
        stem=root/'cache'/f'task_{t}';hidden=where/f'task_{t}.npy'
        if stem.with_suffix('.json').exists() and hidden.is_file():
            before=json.loads(stem.with_suffix('.json').read_text());stats[str(t)]=before;plan+=decl;continue
        store=np.lib.format.open_memmap(hidden,mode='w+',dtype='float16',shape=(len(decl),2,28,257,768));allz=[];cs=[]
        for j,r in enumerate(decl):
            warped=np.stack([shift(f,*direction(r['ep'],r['start']-4+i,r['part'])) for i,f in enumerate(rgb[j])])
            views=np.stack([rgb[j],warped]).reshape(-1,224,224,3);hh=[]
            for chunk in np.array_split(views,7):
                x=torch.tensor(chunk,device='cuda').permute(0,3,1,2).float()/255
                armed[0]=True
                try:
                    with torch.autocast('cuda',dtype=torch.bfloat16):net((x-mean)/std)
                    raise RuntimeError('Tail capture missing')
                except Captured:hh.append(capture.pop())
            h=torch.cat(hh).reshape(2,28,257,768);store[j]=h.cpu().numpy();armed[0]=False
            z=tail(h);allz.append(z.half().cpu().numpy());expected=torch.tensor(base[j],device='cuda').float();cs.extend(F.cosine_similarity(z[0],expected,dim=-1).tolist())
        store.flush();del store
        if min(cs)<.998:raise ValueError((t,min(cs)))
        np.savez(stem.with_suffix('.npz'),z=np.stack(allz),**aux)
        info=dict(source=sha(src),windows=len(decl),min_source_cos=min(cs),shape=[len(decl),2,28,257,768]);write(stem.with_suffix('.json'),info);plan+=decl;stats[str(t)]=info
        print('cached',t,len(decl),round(time.monotonic()-start),flush=True)
    hook.remove()
    write(root/'data_lock.json',dict(plan=plan,tasks=stats,backbone=sha(root/'encoder_v1c_step6000.pt'),protocol=sha(root/'code/PROTOCOL.md'),cache_implementation=sha(Path(__file__)),device=torch.cuda.get_device_name(),trunk_batch=8,tail_batch=56))
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run=p.parse_args();torch.set_num_threads(1);cache(run.root)
