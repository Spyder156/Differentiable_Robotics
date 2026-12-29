"""Package actual exterior camera timelines for all common ACT and released motor starts."""
import argparse
from pathlib import Path
import numpy as np
from common import read,save,digest
from native_branches import sheet


def run(overnight,output):
    root=output/'reader/foundation-films';root.mkdir(exist_ok=True,parents=True)
    foundation={p.stem.removesuffix('_clean'):p for group in ('rollout','replication') for p in (overnight/'clock'/group/'full10').glob('*_clean.npz')}
    gallery=[]
    for p in sorted((overnight/'joint/strong_native/turn_11_turn').glob('*.npz')):
        if p.stem not in foundation:continue
        key=p.stem;parent=foundation[key]
        with np.load(parent) as z:
            sensors=z['initial_sensors'].tolist()
            row=dict(id=key,task=str(z['instruction']),suite=str(z['suite']),init=int(z['init']),same_initial_sensors=sensors,arms={})
            filename=key+'_pi05.webp';sheet(root/filename,z['rgb'])
            row['arms']['pi05']=dict(path='foundation-films/'+filename,w=128,h=128,samples=z['frame_times'].tolist(),
                                     goal=bool(z['success']),steps=int(z['steps']),calls=z['cuts'].tolist(),source=digest(parent))
        for seed in (11,22,33):
            src=overnight/f'joint/strong_native/turn_{seed}_turn'/p.name
            with np.load(src) as z:
                assert z['start'][1:].tolist()==sensors
                filename=key+'_act'+str(seed)+'.webp';sheet(root/filename,z['rgb'])
                row['arms'][str(seed)]=dict(path='foundation-films/'+filename,w=128,h=128,samples=z['frames'].tolist(),
                                            goal=bool(z['success']),steps=int(z['steps']),calls=z['launch'].tolist(),source=digest(src))
        gallery.append(row)
    assert len(gallery)==36
    save(output/'analysis/foundation_films.json',gallery)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('overnight',type=Path);p.add_argument('output',type=Path);a=p.parse_args();run(a.overnight,a.output)
