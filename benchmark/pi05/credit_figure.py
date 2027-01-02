"""Show actual issued chunks and their equal terminal coefficient on paired source episodes."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def choose(root,step):
    native=root/'return_evidence/native_return'/f'step{step:06d}'
    geom=root/'return_evidence/geometry_return'/f'step{step:06d}'
    candidates=[]
    for f in native.glob('batch*/*.summary.npz'):
        cid=f.name.split('.summary')[0];g=geom/f.parent.name/f.name
        if not g.is_file():continue
        if not (f.parent/(cid+'.json')).is_file() or not (g.parent/(cid+'.json')).is_file():continue
        r=json.loads((f.parent/(cid+'.json')).read_text());s=json.loads((g.parent/(cid+'.json')).read_text())
        if r['initial']!=s['initial']:continue
        order=hashlib.sha256(f'source-credit-illustration-v1/{cid}'.encode()).hexdigest()
        candidates.append((r['goal']==s['goal'],order,cid,f,g,r,s))
    if candidates:return min(candidates)


def render(root):
    target=root/'benchmark';target.mkdir(exist_ok=True)
    for step in (2048,512,128):
        pair=choose(root,step)
        if pair:break
    else:return
    _,_,cid,f,g,r,s=pair
    fig=plt.figure(figsize=(12,5.5),layout='constrained');grid=fig.add_gridspec(2,2,width_ratios=(2,1))
    for i,(p,rec,title) in enumerate([(f,r,'Conventional + return'),(g,s,'Signed geometry + return')]):
        with np.load(p,allow_pickle=False) as d:
            photos=d['photos'];selected=np.unique(np.rint(np.linspace(0,len(photos)-1,6)).astype(int))
            img=np.concatenate([np.concatenate([photos[ix,0],photos[ix,1]],axis=0) for ix in selected],axis=1)
            ax=fig.add_subplot(grid[i,0]);ax.imshow(img);ax.axis('off')
            ax.set_title(f"{title}   ·   {'goal reached' if rec['goal'] else 'goal missed'}   ·   {rec['steps']} controls",loc='left',fontsize=11,weight='bold')
            ax2=fig.add_subplot(grid[i,1]);x=d['open'];duration=d['played_controls_per_chunk']
            color='#13756f' if rec['goal'] else '#b75b37';ax2.vlines(x,0,duration,color='#536d80')
            ax2.set_ylim(0,11);ax2.set_ylabel('Controls from each plan');ax2.set_xlabel('Control tick')
            ax2.set_title(f"{len(x)} plans   ·   terminal reward {1 if rec['goal'] else -1:+d}",loc='left',fontsize=10,color=color)
            ax2.spines[['top','right']].set_visible(False)
    fig.suptitle(f"One terminal reward per issued plan   ·   {cid}   ·   {step:,} imitation updates",weight='bold',fontsize=13)
    for ext in ('png','pdf'):fig.savefig(target/f'physical_credit.{ext}',dpi=160)
    plt.close(fig)
    (target/'physical_credit.selection.json').write_text(json.dumps(dict(step=step,case=cid,
        rule='First by prespecified hash among available matched source starts with differing terminal goals, otherwise first matched start. Picture is an illustration; aggregate scores use all enrolled episodes.',
        source_episode_selection_only=True,arms=[r['goal'],s['goal']]),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);render(p.parse_args().root)
