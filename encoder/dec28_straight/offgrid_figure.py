"""Illustrate the registered camera comparison with real off-grid robot endpoints."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def run(root):
    out=root/'offgrid';archive=root.parent/'dec28_clock/continuous';r=json.loads((out/'scene_scores.json').read_text());results=json.loads((out/'results.json').read_text())
    plan=json.loads((archive/'protocol.json').read_text());case=plan['cases'][0]
    goal=0;key=case['key']
    labels=['Initial scene','Requested endpoint','DINO selection','INERTIA selection']
    cameras=('dino','inertia');rows=[next(x for x in r[c+'_white_euclidean_t8__local'] if x['key']==key) for c in cameras]
    choices=[goal]+[row['choices'][goal] for row in rows]
    with np.load(archive/'scenes'/(key+'.npz')) as f:
        xy=f['actions'][5:,:2];state=f['state'][5:,1,:3]*1000;images=[f['rgb']]+[f['images'][5+i,1] for i in choices]
    fig=plt.figure(figsize=(12.5,7.5),layout='constrained');g=fig.add_gridspec(2,4,height_ratios=[1,1.02])
    for j,(im,label) in enumerate(zip(images,labels)):
        ax=fig.add_subplot(g[0,j]);ax.imshow(im);ax.set_xticks([]);ax.set_yticks([])
        ax.set_title(label,fontsize=12,loc='left');ax.set_xlabel('Shared verified start' if j==0 else f'{np.degrees(np.arctan2(*xy[choices[j-1]][::-1]))%360:.1f}°  ·  radius {np.linalg.norm(xy[choices[j-1]]):.2f}  ·  hand error {np.linalg.norm(state[choices[j-1]]-state[goal]):.1f} mm',fontsize=9)
    ax=fig.add_subplot(g[1,:2]);tt=results['metrics'];keys=['dino_white_euclidean_t8__local','inertia_white_euclidean_t8__local'];d,i=[np.asarray(tt[k]['all']['mean_degrees']['per_task']) for k in keys]
    for n,(a,b) in enumerate(zip(d,i)):
        ax.plot([0,1],[a,b],color=('#9fb4ba' if n<10 else '#bed0bc'),alpha=.78,lw=1.1)
    ax.scatter([0,1],[d.mean(),i.mean()],s=55,c=['#b54b27','#12666e'],zorder=5)
    ax.set_xticks([0,1],['DINO','Original INERTIA']);ax.set_xlim(-.28,1.28);ax.set_ylabel('Direction error (degrees)');ax.set_title('Each line is one held-out instruction',fontsize=12,loc='left');ax.spines[['top','right']].set_visible(False)
    ax=fig.add_subplot(g[1,2:]);labs=['DINO','Original INERTIA'];colors=['#b54b27','#12666e']
    for j,k in enumerate(keys):
        v=tt[k]['all']['exact'];center=100*v['mean'];low,high=100*np.asarray(v['interval']);ax.errorbar([j],[center],yerr=[[center-low],[high-center]],fmt='o',color=colors[j],capsize=6,markersize=8,lw=2)
    ax.axhline(6.25,lw=1,ls='--',color='#596c6d');ax.text(.02,6.8,'Uniform selection',fontsize=9,color='#596c6d');ax.set_xlim(-.3,1.3);ax.set_xticks([0,1],labs);ax.set_ylim(0,44);ax.set_ylabel('Exact command selection (%)');ax.spines[['top','right']].set_visible(False);ax.set_title('16 unseen controls, same 16 source neighbors',fontsize=12,loc='left')
    fig.suptitle('A source-trained local visual Jacobian transfers to unseen planar motions',fontsize=18,fontweight='bold',x=.03,ha='left')
    fig.supxlabel('FP32 cameras · 17 × 32 source-whitened regional coordinates · 66 native starts · 22 instructions · 1,056 separately executed endpoint trajectories',fontsize=9)
    for ext in ('png','pdf'):fig.savefig(root/('offgrid_visual_jacobian.'+ext),dpi=170,bbox_inches='tight',facecolor='#fbfcf8')
    plt.close(fig)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();run(a.root)

