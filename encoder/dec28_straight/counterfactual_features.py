"""Extract unconditioned exterior-camera features separately from native supervision."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from pixel_camera import PixelCamera
from train import atomic,sha


@torch.inference_mode()
def run(root,base):
    spec=json.loads((root/'protocol.json').read_text());out=root/'features';out.mkdir(exist_ok=True)
    camera=PixelCamera(base/'dino',base/'data/projections.npz').cuda().eval()
    for part,name in [(('train','validation'),'train'),(('novel',),'novel')]:
        rows=[r for r in spec['rows'] if r['split'] in part]
        while True:
            waiting=[];finished=[]
            for r in rows:
                path=root/'scenes'/(r['key']+'.npz');dst=out/(r['key']+'.npz')
                if not dst.exists():
                    if not path.exists():waiting.append(r['key']);continue
                    with np.load(path) as f:
                        h=f['history'];future=f['rgb'];assert future.shape==(7,2,224,224,3)
                        images=np.concatenate([h,future.reshape(-1,224,224,3)])
                        z=camera.cells(camera.prefix(images)).half().cpu().numpy()
                        tmp=dst.with_suffix('.part')
                        with tmp.open('wb') as fh:np.savez(fh,hist=z[:4],future=z[4:].reshape(7,2,17,32),history_actions=f['history_actions'],actions=f['actions'],q=f['q'])
                        tmp.replace(dst)
                finished.append(dst)
            if not waiting:break
            time.sleep(12)
        atomic(root/('features_'+name+'.complete'),dict(count=len(rows),files={p.name:sha(p) for p in finished},source_plan=sha(root/'protocol.json')))
        print('complete',name,len(rows),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('base',type=Path);a=p.parse_args();torch.set_num_threads(2);run(a.root,a.base)

