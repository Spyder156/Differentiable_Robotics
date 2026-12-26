"""Cache the unchanged first eleven DINO blocks on prespecified real RGB windows."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from pixel_camera import PixelCamera
from train import atomic,sha


def select(splits,indices):
    rows=[];rng=np.random.default_rng(122837)
    for split, episodes in splits.items():
        for ep in sorted(episodes,key=lambda r:r['id']):
            idx=indices[ep['id']];length=idx['T']
            if length<28:raise ValueError((ep['id'],length))
            if split=='train' and length>=56:
                offsets=[int(rng.integers(0,length//2-27)),int(rng.integers(length//2,length-27))]
            else:offsets=[int(rng.integers(0,length-27))]
            for t in offsets:
                rows.append(dict(ep,split=split,t=t,global_frame=idx['start']+t))
    return sorted(rows,key=lambda r:r['global_frame'])


def run(root,rgb,store):
    root=Path(root);rgb=Path(rgb);store=Path(store);store.mkdir(exist_ok=True,parents=True)
    data=root/'data';out=root/'pixel';out.mkdir(exist_ok=True)
    design=json.loads((data/'design.json').read_text())['splits']
    idx={r['ep']:r for r in json.loads((rgb/'index.json').read_text())}
    rows=select(design,idx)
    plan=dict(windows=rows,frames_per_window=28,seed=122837,backbone=sha(root/'dino/model.safetensors'),projection=sha(data/'projections.npz'),rule='Two disjoint 28-frame intervals per source episode where length permits, one independently drawn interval per validation and task-held-out demonstration. Earlier blocks frozen. No held-out supervision or checkpoint selection.',cache_code=sha(Path(__file__)))
    planfile=out/'windows.json'
    if planfile.exists():assert plan==json.loads(planfile.read_text())
    else:atomic(planfile,plan)
    px=PixelCamera(root/'dino',data/'projections.npz').cuda().eval()
    path=rgb/'all_img.npy'
    with path.open('rb') as fh:
        version=np.lib.format.read_magic(fh)
        shape,fortran,dtype=np.lib.format._read_array_header(fh,version)
        assert shape[1:]==(224,224,3) and not fortran and dtype==np.uint8
        offset=fh.tell()
    first=time.monotonic();parity=[]
    for k,r in enumerate(rows):
        dst=store/f'w{k:05d}.npy'
        if dst.exists():continue
        base=offset+r['global_frame']*224*224*3;end=base+28*224*224*3
        while path.stat().st_size<end:time.sleep(3)
        images=np.memmap(path,mode='r',dtype=np.uint8,offset=base,shape=(28,224,224,3))
        h=px.prefix(np.asarray(images).copy())
        if k%100==0:
            with torch.no_grad(),np.load(data/'episodes'/r['file']) as e:
                teacher=torch.tensor(e['raw'][r['t']:r['t']+28],device=h.device)
                compare=px.cells(h)
                parity.append(dict(row=k,feature_mae=float((compare-teacher).abs().mean()),cos=float(torch.nn.functional.cosine_similarity(compare.flatten(1),teacher.flatten(1)).mean())))
        tmp=dst.with_suffix('.part')
        with tmp.open('wb') as file:np.save(file,h.to(torch.float16).cpu().numpy(),allow_pickle=False)
        tmp.replace(dst)
        if k%100==0:print(k,len(rows),'elapsed',round(time.monotonic()-first),'parity',parity[-1],flush=True)
    atomic(out/'cache_receipt.json',dict(windows=len(rows),verified_shape=[28,257,768],manifest_sha=sha(planfile),parity=parity))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('rgb',type=Path);p.add_argument('store',type=Path);a=p.parse_args()
    torch.set_num_threads(2);run(a.root,a.rgb,a.store)

