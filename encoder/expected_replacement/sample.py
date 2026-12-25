"""Generate two replacement families per source window and two fresh target draws."""
import argparse
import json
from multiprocessing.connection import Client
from pathlib import Path
import numpy as np
from donor_collect import actual_cost,digest,image


def sample(root,socket):
    spec=json.loads((root/'registration.json').read_text())
    assert digest(root/'code/sample.py')==spec['source_hash']['sample.py']
    scale=np.maximum(spec['source_action_std'],.001)
    with Client(socket,family='AF_UNIX') as peer:
        for split in ('train','test'):
            dest=root/(split+'_draws');dest.mkdir(exist_ok=True)
            for i,row in enumerate(spec[split]):
                name=row['name'];input_path=root/'windows'/(name+'.npz')
                assert digest(input_path)==row['sha256']
                with np.load(input_path) as z:
                    for draw,pair in enumerate(spec['seeds_by_name'][name],1):
                        fp=dest/f'{name}_{draw}.npz'
                        if fp.exists():
                            with np.load(fp) as old:
                                assert old['plans'].shape==(6,10,7) and list(map(int,old['seeds']))==pair
                            continue
                        plans=[]
                        if split=='train':
                            first=root/'original'/(name+'.npz')
                            assert digest(first)==row['original_sha']
                            with np.load(first) as old:plans.append(old['plans'][0].copy())
                        for j in range(len(plans),6):
                            dt=spec['query_offsets'][j]
                            peer.send(dict(img=image(z,'front',j),wrist=image(z,'wrist',j),state=z['q'][15+dt],task=str(z['task']),seed=pair[int(j>0)]))
                            a=peer.recv()
                            if a.shape!=(10,7) or a.dtype!=np.float32 or not np.isfinite(a).all():raise ValueError(name)
                            plans.append(a)
                        plans=np.stack(plans);cost=actual_cost(plans,z['action'],scale)
                        tmp=fp.with_suffix('.part')
                        with tmp.open('wb') as w:np.savez_compressed(w,plans=plans,cost=cost,seeds=np.array(pair,dtype=np.uint64))
                        tmp.replace(fp)
                if (i+1)%20==0:print(split,i+1,'of',len(spec[split]),flush=True)
            (root/(split+'.complete')).write_text(str(len(spec[split])))
        peer.send(None)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('root',type=Path);cli.add_argument('socket');a=cli.parse_args();sample(a.root,a.socket)

