"""Publication-size figure combining native camera decisions with paired task-level uncertainty."""
from pathlib import Path
import argparse,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from protocol import ARMS,FAMILIES
from viewer import LABEL


def main(root):
    d=json.loads((root/'scores.json').read_text());rows=json.loads((root/'physical_rows.json').read_text());candidates=[r for r in rows if r['goal']=='corner' and not r['initial_hit']]
    if not candidates:return
    # The specimen is an ordinary case closest to the median signed physical benefit, chosen without visual inspection.
    delta=np.array([r['arms']['raw_euclidean']['ee_mm']-r['arms']['raw_metric']['ee_mm'] for r in candidates]);idx=np.argsort(np.abs(delta-np.median(delta)),kind='stable')[0];r=candidates[int(idx)]
    case=r['case'];g=FAMILIES.index(r['goal']);A=['raw_euclidean','raw_metric','raw_direct'];fig=plt.figure(figsize=(12.4,9.4),layout='constrained')
    fig.patch.set_facecolor('#fafaf7');grid=fig.add_gridspec(2,1,height_ratios=[2.65,1]);top=grid[0].subgridspec(3,6,wspace=.04,hspace=.04)
    with np.load(root/'native'/(case+'.npz')) as z:
        for i,arm in enumerate(A):
            for t in range(6):
                ax=fig.add_subplot(top[i,t]);im=z['goal_rgb'][g,-1] if t==5 else z['rgb'][g,ARMS.index(arm),t];ax.imshow(im);ax.set_xticks([]);ax.set_yticks([])
                for sp in ax.spines.values():sp.set_visible(False)
                if i==0:ax.set_title('Target' if t==5 else ('Start' if t==0 else f'{4*t} controls'),fontsize=11,fontweight='bold')
                if t==0:ax.set_ylabel({'raw_euclidean':'Euclidean','raw_metric':'Calibrated','raw_direct':'Inverse'}[arm],weight='bold',fontsize=11)
                if t==4:ax.set_xlabel(f"{r['arms'][arm]['ee_mm']:.1f} mm hand · {r['arms'][arm]['jaw_mm']:.1f} mm jaw",fontsize=8)
    bottom=grid[1].subgridspec(1,2,width_ratios=[1.2,1]);ax=fig.add_subplot(bottom[0,0]);arms0=['hold','raw_euclidean','raw_metric','straight_metric','raw_direct','oracle'];stats=d['arms']['all']
    for j,a in enumerate(arms0):
        s=stats[a]['hit'];mu=100*s['mean'];lo,hi=np.array(s['task95'])*100;ax.errorbar(mu,j,xerr=np.array([[max(0,mu-lo)],[max(0,hi-mu)]]),fmt='o',color='#26715e' if a=='raw_metric' else '#466777',capsize=3)
    ax.set_yticks(range(len(arms0)),[LABEL[a] for a in arms0],fontsize=8);ax.invert_yaxis();ax.set_xlim(-3,103);ax.set_xlabel('Reaches both tolerances (%) · 95% interval across tasks',fontsize=9);ax.grid(axis='x',alpha=.15)
    ax2=fig.add_subplot(bottom[0,1]);keys=['raw_metric_minus_raw_euclidean','straight_metric_minus_straight_euclidean','raw_metric_minus_raw_openloop','raw_metric_minus_raw_direct'];labels=['DINO calibrated − Euclidean','Straight calibrated − Euclidean','Feedback − initial plan','DINO calibrated − inverse']
    for j,k in enumerate(keys):
        z=d['paired']['all'][k]['hit'];mu=100*z['mean'];lo,hi=np.array(z['task95'])*100;ax2.errorbar(mu,j,xerr=np.array([[max(0,mu-lo)],[max(0,hi-mu)]]),fmt='o',color='#26715e',capsize=3)
    ax2.set_yticks(range(len(keys)),labels,fontsize=8);ax2.invert_yaxis();ax2.axvline(0,linestyle='--',color='#888',linewidth=1);ax2.set_xlabel('Paired change in physical reach rate (percentage points)',fontsize=9);ax2.grid(axis='x',alpha=.15)
    for a in [ax,ax2]:
        a.spines['right'].set_visible(False);a.spines['top'].set_visible(False)
    fig.suptitle('Replanning four-tick movements from real camera feedback',fontsize=18,fontfamily='serif',fontweight='bold')
    fig.savefig(root/'visual_servo.pdf');fig.savefig(root/'visual_servo.png',dpi=150);plt.close(fig)
    (root/'figure_provenance.json').write_text(json.dumps(dict(case=case,family=r['goal'],selection='Closest to median signed DINO calibrated vs Euclidean hand-error difference among nontrivial corner targets, ties in registered order.',goals=len(rows)),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();main(a.root)
