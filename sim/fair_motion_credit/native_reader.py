"""Export both real camera views and reconstructed temporal-path triplets on matched native rollouts."""
import json
from pathlib import Path
import numpy as np
from reader import sheet
from protocol import ROOT

TAGS=('fixed10','joint_binary_direct_11','joint_binary_turn_11')


def build(root):
    native=root/'native';out=root/'reader/live';out.mkdir(exist_ok=True)
    episodes=[];spec={}
    for tag in TAGS[1:]:
        p=root/'models'/(tag+'.json')
        if not p.is_file():return 0
        with p.open() as f:spec[tag]=json.load(f)['display_source_pca']
    paths=sorted((native/'fixed10').glob('*.npz'))
    for f in paths:
        if not all((native/t/f.name).is_file() for t in TAGS):continue
        tapes=[];recs=[]
        for tag in TAGS:
            with np.load(native/tag/f.name) as z:
                tapes.append((z['front'],z['wrist']))
                n=int(z['steps']);ct=z['candidate_ticks'];r=dict(ticks=z['frames'].tolist(),steps=n,goal=int(z['success']),launch=z['launch'].tolist(),ct=ct.tolist(),qz=(1000*(z['q'][:,2]-z['q'][0,2])).round().astype(int).tolist(),grip=z['a'][:,-1].astype(int).tolist())
                if tag in spec and len(ct):
                    view=spec[tag];X=z['candidate_points'].astype('f');b=np.asarray(view['basis']);mu=np.asarray(view['mean'])
                    p=(X-mu)@b.T
                    r.update(points=p.round(3).tolist(),margin=(z['utility'][ct]-float(z['threshold'])).round(4).tolist(),
                             fraction=sum(view['fractions']),axis=(z['candidate_axis'].astype('f')@b.T).round(4).tolist())
                recs.append(r);label=str(z['task_name']);key=str(z['id'])
        image=key+'.jpg';size=sheet(out/image,tapes);episodes.append(dict(id=key,title=label,arms=recs,image=image,size=size))
    if not episodes:return 0
    (out/'data.js').write_text('const trials='+json.dumps(episodes,separators=(',',':'),allow_nan=False)+';')
    (out/'index.html').write_text(Path(__file__).with_name('native_reader.html').read_text())
    return len(episodes)
if __name__=='__main__':print(build(ROOT))
