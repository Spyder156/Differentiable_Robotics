"""Standalone scientific figures from verified native endpoints and measured schedules."""
import numpy as np
from score import read

PALETTE={'native':'#53708f','native_return':'#29755e','geometry_return':'#ab4c34','geometry_wide':'#603889'}
LABEL={'native':'ACT imitation','native_return':'ACT + return','geometry_return':'Causal turn + return','geometry_wide':'Episode-wide turn'}
def figures(root,report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=[r for r in report['rows'] if r['role']=='held' and r['n']==80]
    if rows:
        fig,axes=plt.subplots(1,2,figsize=(9,3.3),layout='constrained',sharey=True)
        for arm in ('native','native_return','geometry_return'):
            items=sorted((r for r in rows if r['arm']==arm),key=lambda r:r['step'])
            if not items:continue
            steps=[r['step'] for r in items];hours=[read(root/'models'/f"{arm}_{s}.json")['total_training_gpu_seconds']/3600 for s in steps]
            for ax,x in zip(axes,(steps,hours)):
                ax.plot(x,[100*r['success']/80 for r in items],marker='o',label=LABEL[arm],color=PALETTE[arm]);ax.grid(axis='y',alpha=.3)
        axes[0].set_xscale('log');axes[0].set_xticks([2500,10000,40000],['2,500','10,000','40,000']);axes[0].set_xlim(2200,47000)
        axes[0].set_ylabel('Official whole-task success (%)');axes[0].set_xlabel('Imitation optimizer updates')
        axes[1].set_xlabel('Training accelerator hours');axes[1].legend(fontsize=8);axes[1].set_ylim(-1,max(10,min(105,1.16*max(100*r['success']/80 for r in rows)+2)))
        dest=root/'learning_curve.png';fig.savefig(dest,dpi=170);plt.close(fig)
    if (root/'wide/scores.json').exists():
        w=read(root/'wide/scores.json')['methods'];fig,ax=plt.subplots(figsize=(10.5,3.1),layout='constrained')
        case='spatial_t00_i25'
        for i,(arm,info) in enumerate(w.items()):
            e=info['example'][case];opens=np.array(e['openings']);stop=e['controls'];ax.hlines(i,0,stop,color=PALETTE[arm],lw=2);ax.vlines(opens,i-.2,i+.2,color=PALETTE[arm],lw=1.4)
            ax.scatter([stop],[i],color=PALETTE[arm],marker='x',s=30)
        ax.set_yticks(range(len(w)),[LABEL[a] for a in w]);ax.invert_yaxis();ax.set_xlim(-2,222);ax.set_xticks(range(0,221,20));ax.set_xlabel('Actual LIBERO control tick (20 Hz)');ax.grid(axis='x',alpha=.2)
        ax.set_title('Spatial instruction 0, layout 25. Each tick mark opens one 100-command plan.',fontsize=11)
        fig.savefig(root/'wide/actual_openings.png',dpi=170);plt.close(fig)
