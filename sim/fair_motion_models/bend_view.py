"""Source-fitted views of the latent turns that actually trigger the immutable reader."""
import hashlib
import json
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image

from angle_dispatch import seal,sha
from contact_dispatch import send,recv
from mirror import BASE,REMOTE,write
from optional import optional_lane

S=Path(__file__).parent;OUT=BASE/'reader/bend';REMOTE_DIR='/tmp/fair_motion_models'


def render(ep, instruction, data):
    nick={'magnitude':'Timing gradient reaches the mixer','magnitude_stop':'Timing gradient stopped at the cutter'};fig=plt.figure(figsize=(12.5,7.3),layout='constrained');gs=fig.add_gridspec(3,2,height_ratios=(.64,1.56,.79));fig.get_layout_engine().set(h_pad=.08)
    for c,(key,label)in enumerate(nick.items()):
        seq=data[key]['cases'][str(ep)];xyz=np.asarray(seq['xyz_triple']);start=np.array(seq['starts']);orig=np.array(seq['origin']);t=np.arange(len(orig));k=len(t)//2
        im=np.concatenate([np.asarray(Image.open(BASE/'reader/media'/f'e{ep}'/f'{v}_{k:04d}.webp'))for v in(0,1)],axis=1);top=fig.add_subplot(gs[0,c]);top.imshow(im);top.axis('off');top.set_title('Exterior and wrist at control '+str(k),fontsize=9)
        ax=fig.add_subplot(gs[1,c],projection='3d');colors=plt.get_cmap('viridis')
        for begin in np.unique(orig):
            mask=orig==begin;vals=xyz[mask,-1];ax.plot(*vals.T,color=colors(.10+.78*begin/len(t)),lw=1.9)
        for i in start[1:]:
            if seq['eligible'][i]:ax.scatter(*xyz[i,-1],s=20,color='#bc4d27',depthshade=False)
        # Equal 3D unit scale within each model. The learned coordinate systems have independent source PCs.
        span=np.ptp(xyz[:,-1],axis=0);ax.set_box_aspect(np.maximum(span,.001),zoom=.86);ax.set_xticks([]);ax.set_yticks([]);ax.set_zticks([]);ax.view_init(23,-63);ax.set_title(f'{label}\n{len(start)} paid plans · distinct source-fitted PC axes',fontsize=11,fontweight='bold')
        ay=fig.add_subplot(gs[2,c]);theta=seq['threshold_degrees'];angle=np.asarray([np.nan if x is None else x for x in seq['angle_degrees']]);ay.plot(t,angle,color='#126f6b',lw=1.5);ay.axhline(theta,color='#805a3b',lw=1.25,ls='--');elected=start[np.asarray(seq['eligible'])[start]];ay.scatter(elected,angle[elected],s=17,c='#bc4d27',zorder=3);forced=start[(start>0)&~np.asarray(seq['eligible'])[start]];ay.scatter(forced,np.zeros(len(forced)),s=24,marker='|',c='#536574');ay.set(xlim=(0,len(t)-1),ylim=(-3,182),xlabel='Recorded control',ylabel='Full 96-D turn (degrees)');ay.set_yticks([0,90,180]);ay.spines[['top','right']].set_visible(False)
        ay.legend(handles=[Line2D([],[],ls='--',c='#805a3b',label=f'Source threshold {theta:.1f}°'),Line2D([],[],marker='o',c='#bc4d27',ls='',label='Elected cut'),Line2D([],[],marker='|',c='#536574',ls='',label='Forced age 20')],loc='upper right',fontsize=7,frameon=False,ncol=2)
    fig.suptitle(f'How timing gradients shape a fixed curvature cutter\n“{instruction}” · recorded demonstration {ep}',fontsize=16)
    for ext in ('png','pdf'):fig.savefig(OUT/f'episode_{ep}.{ext}',dpi=160,bbox_inches='tight')
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True,parents=True);family=BASE/'curvature/models/family_11_9600.json';ref=BASE/'reader/example_lock.json';examples=json.loads((BASE/'reader/examples.json').read_text())['examples'];r=json.loads(ref.read_text());spec=json.loads(family.read_text());weights={k:spec[k]for k in ('magnitude','magnitude_stop')};cfg=dict(cases=r['cases'],source=r['source_training_episodes'],weights=weights)
    seal(OUT/'inputs.json',dict(original_example_sha=sha(ref),family=sha(family),cfg=cfg,code={k:sha(S/k)for k in ('bend_trace.py','bend_view.py','quota_remote.py','curvature.py','model.py')},scope='Descriptive mechanism illustration using two prespecified recordings, fixed source PCA, full 96-dimensional operative angle and the currently held plan. Each segment ends at a request. Hindsight five-command error available only in the supplemental file.'))
    remote=['bend_trace.py','quota_remote.py']
    for name in remote:subprocess.run(REMOTE+[f'cat > {REMOTE_DIR}/{name}'],input=(S/name).read_bytes(),check=True)
    dest=OUT/'measurements.json'
    if not dest.exists():
        with optional_lane(),(OUT/'run.log').open('ab',buffering=0)as log,subprocess.Popen(REMOTE+[f'cd {REMOTE_DIR} && OMP_NUM_THREADS=1 python -u bend_trace.py'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log)as job:
            send(job,json.dumps(cfg).encode());
            for k,digest in weights.items():p=BASE/'curvature/models'/f'{k}_11_9600.pt';assert sha(p)==digest;send(job,p.read_bytes())
            raw=recv(job,'measurements.json');assert job.wait()==0;write(dest,raw)
    data=json.loads(dest.read_text());
    for ex in examples:render(ex['episode'],ex['instruction'],data)
    seal(OUT/'verified.json',dict(registration=sha(OUT/'inputs.json'),measurements=sha(dest),max_rule_error=max(r['max_rule_error']for study in data.values()for r in study['cases'].values()),figures={p.name:sha(p)for p in OUT.glob('episode_*.png')}))


if __name__=='__main__':main()
