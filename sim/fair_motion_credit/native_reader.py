"""Export both real camera views and reconstructed temporal-path triplets on matched native rollouts."""
import json
from pathlib import Path
import numpy as np
from reader import sheet
from protocol import ROOT

TAGS=('fixed10','joint_binary_direct_11','joint_binary_turn_11')


def build(root,full=False):
    native=root/'native';out=root/('reader/complete-updates' if full else 'reader/live');out.mkdir(exist_ok=True)
    tags=('fixed10','full_direct','full_turn') if full else TAGS
    def trial_directory(tag):return root/'fullstep/native' if full and tag!='fixed10' else native
    episodes=[];spec={}
    for tag in tags[1:]:
        p=(root/'fullstep' if full else root)/'models'/(tag+'.json')
        if not p.is_file():return 0
        with p.open() as f:spec[tag]=json.load(f)['display_source_pca']
    for f in sorted((native/'fixed10').glob('*.npz')):
        if not all((trial_directory(t)/t/f.name).is_file() for t in tags):continue
        tapes=[];recs=[]
        for tag in tags:
            with np.load(trial_directory(tag)/tag/f.name) as z:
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
    text=Path(__file__).with_name('native_reader.html').read_text()
    note=('Both learned clocks in this panel completed all 240 physical-return updates, with thresholds calibrated on source tapes.' if full else
          'Source validation selected zero terminal updates for both seed11 primary clocks. This panel shows the common initial timing features after source query-rate calibration.')
    (out/'index.html').write_text(text.replace('SCOPE_NOTE',note))
    return len(episodes)
if __name__=='__main__':print(build(ROOT))
