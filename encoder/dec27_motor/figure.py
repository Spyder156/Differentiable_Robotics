"""Paper figure with measured-feedback ablation and identical-start raw recordings."""
import json
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def render(root):
    d=json.loads((root/'extra-complete.json').read_text());offline=json.loads((root/'offline_ages.json').read_text())
    fig=plt.figure(figsize=(12,8),layout='constrained');grid=fig.add_gridspec(3,2,height_ratios=[1.5,1,1])
    ax=fig.add_subplot(grid[0,0])
    for kind,cond,name,color in [('act','live','ACT sequence','#a65423'),('hybrid','live','Hybrid sequence','#316f86'),('destination','live','Destination, live expert feedback','#225c40'),('destination','held_feedback','Destination, held feedback','#94832e')]:
        vals=np.array([offline[f'unseen/{kind}/{seed}/{cond}']['translation_mae'] for seed in (11,22)])
        ax.plot(np.arange(16),vals.mean(0),label=name,color=color,lw=2)
        ax.fill_between(np.arange(16),vals.min(0),vals.max(0),alpha=.13,color=color)
    ax.set(title='A   Expert history · withheld instruction tasks',xlabel='Controls since the launch',ylabel='Translation-command MAE',ylim=(0,None));ax.legend(fontsize=7)
    ax=fig.add_subplot(grid[0,1]);names=['act_fixed10','act_ensemble','destination_fixed10','hybrid_fixed10','hybrid_ensemble','hybrid_zero']
    pretty=['ACT, fixed 10','ACT, ensemble','Destination, feedback','Hybrid, fixed 10','Hybrid, ensemble','Hybrid, zero destination']
    vals=[d['arms'][n]['success'] for n in names];ax.barh(pretty,vals,color=['#a65423','#a65423','#225c40','#316f86','#316f86','#777'])
    ax.set(xlim=(0,16),xlabel='Native successes in 16 trajectories',title='B   Eight familiar-task starts × two training seeds');ax.invert_yaxis();ax.bar_label(ax.containers[0],fmt='%d',padding=2)
    for i,(mode,name) in enumerate([('act_fixed10','ACT'),('hybrid_fixed10','Hybrid')]):
        ax=fig.add_subplot(grid[1+i,:])
        with np.load(root/'rows'/f'{mode}_11_object_0_23.npz') as a:
            ticks=a['times'];ns=[int(np.argmin(abs(ticks-x))) for x in [0,32,64,96,128]]
            ax.imshow(np.concatenate(a['rgb'][ns],axis=1));outcome='success' if bool(a['success']) else 'failure'
            ax.set_title(f'{chr(67+i)}   {name} · object task 0, start 23, seed 11 · {outcome}',loc='left',fontsize=10)
            w=a['rgb'].shape[2];ax.set_xticks(np.arange(5)*w+w/2,[f'Control {ticks[n]}' for n in ns],fontsize=8);ax.set_yticks([])
    fig.savefig(root/'act-destination.pdf');fig.savefig(root/'act-destination.png',dpi=150);plt.close(fig)


if __name__=='__main__':render(Path(sys.argv[1]))
