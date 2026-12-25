"""Redraw the exact released public motor with independent, precommitted noise pairs."""
import argparse
from hashlib import sha256
import io
import json
from multiprocessing.connection import Client
from pathlib import Path
import numpy as np
from PIL import Image


def digest(path):return sha256(path.read_bytes()).hexdigest()


def seed(window,draw,ordinal):
    text=f'foundation-clock/{window}/{ordinal}' if draw==0 else f'foundation-redraw/v1/{window}/draw-{draw}/ordinal-{ordinal}'
    return int.from_bytes(sha256(text.encode()).digest()[:8],'little')


def actual_cost(plans,truth,scale):
    return np.array([np.abs((np.concatenate((plans[0,:d],plans[j,:16-d]))-truth)/scale).mean() for j,d in enumerate(range(6,11),1)])


def image(z,view,i):
    offsets=z[view+'_offsets'];buf=z[view][offsets[i]:offsets[i+1]].tobytes()
    with Image.open(io.BytesIO(buf)) as im:return np.asarray(im.convert('RGB'))


def collect(root,socket):
    protocol=json.loads((root/'registration.json').read_text())
    if digest(root/'code/collect.py')!=protocol['sources']['collect.py']:raise ValueError('Sampler changed after lock')
    dest=root/'new_costs';dest.mkdir(exist_ok=True)
    scale=np.maximum(np.array(protocol['source_action_std']),.001);order=[(draw,r) for draw in [1,2] for r in protocol['windows']]
    with Client(socket,family='AF_UNIX') as peer:
        for pos,(draw,r) in enumerate(order):
            name=r['name'];path=dest/f'{name}_draw{draw}.npz';expected=r['seeds'][str(draw)]
            if path.exists():
                with np.load(path) as f:
                    if list(map(int,f['noise_seeds']))!=expected or f['plans'].shape!=(6,10,7) or not np.isfinite(f['cost']).all():raise ValueError(path)
                continue
            packet=root/'windows'/f'{name}.npz'
            if digest(packet)!=r['input_sha256']:raise ValueError(name)
            with np.load(packet) as z:
                plans=[]
                for j,d in enumerate(protocol['query_offsets']):
                    peer.send(dict(img=image(z,'front',j),wrist=image(z,'wrist',j),state=z['q'][15+d],task=str(z['task']),seed=expected[int(j>0)]))
                    action=peer.recv()
                    if action.shape!=(10,7) or action.dtype!=np.float32 or not np.isfinite(action).all():raise ValueError('Invalid real public motor proposal')
                    plans.append(action)
                array=np.stack(plans);cost=actual_cost(array,z['action'],scale)
            tmp=path.with_suffix('.part')
            with tmp.open('wb') as out:np.savez_compressed(out,cost=cost,plans=array,noise_seeds=np.asarray(expected,dtype=np.uint64))
            tmp.replace(path)
            if (pos+1)%15==0:print('completed independent genuine public motor draws',pos+1,'of',len(order),flush=True)
        peer.send(None)
    print('completed both registered noise draws for all windows',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('socket');args=p.parse_args();collect(args.root,args.socket)

