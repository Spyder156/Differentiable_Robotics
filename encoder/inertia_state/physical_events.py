"""Record common-history native jaw and end-effector interventions, without task feedback."""
import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import numpy as np
from PIL import Image
from sim_client import Sim


def resize(x):return np.asarray(Image.fromarray(x).resize((224,224),Image.Resampling.BICUBIC))


def collect(folder,port):
    folder.mkdir(exist_ok=True,parents=True);out=folder/'episodes';out.mkdir(exist_ok=True)
    spec=dict(suites=['spatial','object','goal','10'],tasks=[0,4],initials={'calibration':[6,26],'test':[17,44]},prefix_hold_steps=12,branch_steps=8,sample_ticks=[1,3,8],action={'hold':[0,0,0,0,0,0,-1],'close':[0,0,0,0,0,0,1],'translate':[.06,0,0,0,0,0,-1]},nuisance='Branches translate all post-fork 224x224 images of the hold stream by exactly one pixel in each cardinal direction with reflected edges. Also evaluate isolated one-frame versions.',criteria='per-scene native jaw/EE shift in mm, full-vector event / median true pixel-shift distance at tick 1/3/8; deterministic frozen representation, all scenes retained.',protocol='Independent native study authorized after existing representation and imitation results; descriptive, benchmark task IDs are reused.')
    path=folder/'plan.json'
    if path.exists() and json.loads(path.read_text())!=spec:raise ValueError('Physical assay settings changed')
    path.write_text(json.dumps(spec,indent=2));s=Sim(port=port,server=str(folder.parent/'code/sim_server.py'),log=str(folder/'server.log'))
    try:
        for split,inits in spec['initials'].items():
            for suite,task,init in product(spec['suites'],spec['tasks'],inits):
                key=f'{split}_{suite}_{task}_{init}';dest=out/f'{key}.npz'
                if dest.exists():continue
                recorded={};images=None;states=None;before=None;finger=None
                for arm,command in spec['action'].items():
                    row=s.fresh_reset(suite,task,init);initial=s.fingerprint();prefix=[resize(row['img'])];q=[row['state']]
                    for _ in range(spec['prefix_hold_steps']):
                        row=s.step(spec['action']['hold']);prefix.append(resize(row['img']));q.append(row['state'])
                    current=s.fingerprint();prefix=np.stack(prefix);q=np.stack(q)
                    if before is None:before=initial;finger=current;images=prefix;states=q
                    if before!=initial or finger!=current or not np.array_equal(images,prefix) or not np.array_equal(states,q):raise RuntimeError(f'Native fork mismatch in {key} {arm}')
                    frames=[];measured=[]
                    for _ in range(spec['branch_steps']):
                        row=s.step(command);frames.append(resize(row['img']));measured.append(row['state'])
                    recorded[arm]=np.stack(frames);recorded[arm+'_q']=np.stack(measured)
                tmp=dest.with_suffix('.part')
                with tmp.open('wb') as f:np.savez_compressed(f,history=images,history_q=states,initial_fingerprint=before,fork_fingerprint=finger,prefix_sha256=sha256(images.tobytes()+states.tobytes()).hexdigest(),**recorded)
                tmp.replace(dest);print('native scene',key,flush=True)
    finally:s.close()
    (folder/'complete.json').write_text(json.dumps(dict(n=32,files={p.name:sha256(p.read_bytes()).hexdigest() for p in sorted(out.glob('*.npz'))}),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);p.add_argument('--port',type=int,default=17730);a=p.parse_args();collect(a.folder,a.port)
