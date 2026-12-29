"""Package the actual two camera views from all eight balanced fixed/direct/turn rollouts."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from protocol import sha, write

TAGS={'fixed':'fixed_11','direct':'reward_fixed_direct_11','turn':'reward_fixed_turn_11'}

def build(credit,native):
    audit=json.loads((credit/'target_audit.json').read_text())
    assert 'native_reward/wave8' in audit['matched']
    cases=json.loads((native/'protocol.json').read_text())['cases'][:8]
    output=credit/'reader';folder=output/'deployment';folder.mkdir(exist_ok=True,parents=True)
    rows={}
    for case in cases:
        i=case['id'];arms={}
        for name,tag in TAGS.items():
            src=native/'trials'/tag/(i+'.npz')
            with np.load(src) as z:
                frames=z['frames'].astype(int);image=z['rgb'];wrist=z['wrist_rgb'];n,h,w,_=image.shape;cols=10
                assert len(frames)==n and np.all(np.diff(frames)>0) and frames[-1]==int(z['steps'])
                assert len(wrist)==n and str(z['weight_sha256']) and z['launch'][0]==0
                asset=folder/(i+'_'+name+'.webp')
                if not asset.exists():
                    atlas=Image.new('RGB',(2*w*cols,h*((n+cols-1)//cols)))
                    for k in range(n):
                        x,y=k%cols*2*w,k//cols*h
                        atlas.paste(Image.fromarray(image[k]),(x,y));atlas.paste(Image.fromarray(wrist[k]),(x+w,y))
                    atlas.save(asset,format='WEBP',lossless=True,method=2)
                arms[name]=dict(atlas='deployment/'+asset.name,width=w,height=h,cols=cols,frames=frames.tolist(),launch=z['launch'].astype(int).tolist(),
                                steps=int(z['steps']),goal=int(z['success']),initial=z['start'].tolist(),receipt=sha(src))
                task=str(z['task_name'])
        assert len({tuple(a['initial']) for a in arms.values()})==1
        rows[i]=dict(task=task,suite=case['suite'],exposure=case['exposure'],arms=arms)
    write(folder/'manifest.json',dict(rows=rows,audit=sha(credit/'target_audit.json'),selection='All eight balanced complete native starts, every policy and both cameras.'))
    print('camera assets',len(rows)*len(TAGS),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('credit',type=Path);p.add_argument('native',type=Path);a=p.parse_args();build(a.credit,a.native)
