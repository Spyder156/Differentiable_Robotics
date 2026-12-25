"""Query the unmodified official motor on exactly registered demonstration frames."""
import argparse
import hashlib
from io import BytesIO
import json
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np
from PIL import Image


def derive(name,ordinal):
    return int.from_bytes(hashlib.sha256(f'foundation-clock/{name}/{ordinal}'.encode()).digest()[:8],'little')


def image(z,stream,i):
    offsets=z[stream+'_offsets']
    buf=z[stream][offsets[i]:offsets[i+1]].tobytes()
    with Image.open(BytesIO(buf)) as im:return np.array(im.convert('RGB'))


def collect(root,stage,sock):
    proto=json.loads((root/'protocol.json').read_text())
    if stage=='test' and not (root/'heads/lock.json').exists():raise ValueError('Fit and seal the source heads first')
    take={'train','calibration'} if stage=='source' else {'test'}
    directory=root/'costs';directory.mkdir(exist_ok=True)
    std=np.maximum(np.array(proto['source_action_std']),.001)
    with Client(sock,family='AF_UNIX') as conn:
        for row in proto['windows']:
            if row['split'] not in take:continue
            name=row['name'];path=directory/(name+'.npz')
            if path.exists():continue
            src=root/'windows'/(name+'.npz')
            if hashlib.sha256(src.read_bytes()).hexdigest()!=row['sha256']:raise ValueError('Window checksum differs')
            with np.load(src) as z:
                plans=[]
                for i,d in enumerate(proto['query_offsets']):
                    conn.send(dict(img=image(z,'front',i),wrist=image(z,'wrist',i),state=z['q'][15+d],
                                   task=str(z['task']),seed=derive(name,int(i>0))))
                    plan=conn.recv()
                    if plan.shape!=(10,7) or not np.isfinite(plan).all():raise ValueError('Invalid official plan')
                    plans.append(plan)
                truth=z['action'];cost=[]
                for j,d in enumerate(range(6,11),1):
                    acted=np.r_[plans[0][:d],plans[j][:16-d]]
                    cost.append(np.abs((acted-truth)/std).mean())
            tmp=path.with_suffix('.part')
            with tmp.open('wb') as handle:
                np.savez_compressed(handle,cost=np.array(cost),plans=np.stack(plans),
                    noise_seeds=np.array([derive(name,0),derive(name,1)],dtype=np.uint64))
            tmp.replace(path)
            print(name,flush=True)
        conn.send(None)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('stage',choices=['source','test']);p.add_argument('socket')
    args=p.parse_args();collect(args.root,args.stage,args.socket)
