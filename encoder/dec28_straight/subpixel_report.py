"""Aggregate smooth camera translations across matched native task/start cells."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


PANEL=('Image pixels','DINO native','INERTIA native','Actual straightened visual tail')


def display(root):
    directory=root/'subpixel'
    raw=json.loads((directory/'results.json').read_text());rows=raw['rows']
    assert len(rows)==16*2*4 and len({r['scene'] for r in rows})==16
    result={}
    def aggregate(kept,name,metric):
        group={}
        for row in kept:
            # Two directions from the same image and two initializations from one
            # named task are in one statistical unit.
            scene=row['scene'];task=scene.rsplit('_',1)[0]
            group.setdefault(task,[]).append(row['metrics'][name][metric])
        tasks=sorted(group);assert len(tasks)==8
        return np.stack([np.mean(group[t],axis=0) for t in tasks])
    def summary(x):
        draws=np.random.default_rng(318513).integers(len(x),size=(10000,len(x)))
        return dict(mean=x.mean(0).tolist(),interval=np.percentile(x[draws].mean(1),[2.5,97.5],axis=0).tolist())
    for variant in ('float_fp32','sensor8_fp32','float_bf16','sensor8_bf16'):
        subset=[r for r in rows if r['variant']==variant]
        result[variant]={}
        for name in PANEL:
            measured={key:summary(aggregate(subset,name,key)) for key in ('median_angles','relative_derivative_drift','step_cv','zero_steps')}
            result[variant][name]=measured
    diff={}
    for name in PANEL[1:]:
        low=aggregate([r for r in rows if r['variant']=='float_fp32'],name,'median_angles')
        sensor=aggregate([r for r in rows if r['variant']=='sensor8_fp32'],name,'median_angles')
        bfloat=aggregate([r for r in rows if r['variant']=='float_bf16'],name,'median_angles')
        both=aggregate([r for r in rows if r['variant']=='sensor8_bf16'],name,'median_angles')
        diff[name]=dict(raw_bfloat_minus_fp32=summary(bfloat-low),sensor8_minus_float_fp32=summary(sensor-low),combined_minus_full=summary(both-low))
    file=directory/'summary.json'
    file.write_text(json.dumps(dict(samples=16,directions=2,task_cells=8,median_angle_steps=[.25,.5,1,2],
        derivative_step_pairs=['1 vs 0.5','0.5 vs 0.25','0.25 vs 0.125','0.125 vs 0.0625'],precision=result,paired=diff,
        outside_range_fraction=float(np.mean([r['outside_sensor_range'] for r in rows]))),indent=2))
    # Derive display translations from the same reflected Fourier interpolation,
    # independent of the model running environment.
    case=sorted((root/'physical/episodes').glob('*.npz'))[0]
    with np.load(case) as f:im=f['history'][-1]
    world=raw['examples'];plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,3,figsize=(10.8,7.2),layout='constrained')
    fig.patch.set_facecolor('#fbfcf8')
    edge=np.pad(im,((0,0),(14,14),(0,0)),mode='reflect')
    for col,shift in enumerate([-14,0,14]):
        width=im.shape[1];axes[0,col].imshow(edge[:,14-shift:14-shift+width])
        axes[0,col].axis('off');axes[0,col].set_title(f'Camera translation {shift:+d} pixels',loc='left')
    for ax,name in zip(axes[1],PANEL[1:]):
        for variant,label,color in [('float_fp32','Continuous input · FP32','#12646c'),('sensor8_bf16','8-bit sensor · BF16','#b44d28')]:
            a=result[variant][name]['median_angles'];x=[.25,.5,1.,2.]
            ax.plot(x,a['mean'],'o-',lw=1.8,label=label,color=color)
            ax.fill_between(x,a['interval'][0],a['interval'][1],color=color,alpha=.12)
        ax.set_title(name,loc='left');ax.set_xticks(x);ax.set_xlim(.18,2.07);ax.set_xlabel('Translation between samples (pixels)');ax.grid(axis='y',alpha=.2)
    axes[1,0].set_ylabel('Median turn (degrees)');axes[1,0].legend(fontsize=8)
    fig.suptitle('A known smooth camera motion separates sampling and encoder effects',fontsize=16)
    fig.savefig(root/'subpixel_camera_response.pdf',bbox_inches='tight',facecolor=fig.get_facecolor());fig.savefig(root/'subpixel_camera_response.png',dpi=170,facecolor=fig.get_facecolor());plt.close(fig)
    # Export a small example packet to the standalone browser figure.
    from build_viewer import jpeg
    example=dict(scene=case.stem,offsets=list(range(-14,15)),images=[jpeg(edge[:,14-d:14-d+im.shape[1]]) for d in range(-14,15)],
                 paths={v:{n:m for n,m in groups.items() if n in PANEL} for v,groups in world.items()})
    (directory/'viewer.json').write_text(json.dumps(example,separators=(',',':')))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();display(a.root)

