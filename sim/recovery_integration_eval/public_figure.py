"""Show recovery utility against each motor's own physical continuation baseline."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from common import read,save,paired


def render(root):
    base=read(root/'foundation/summary.json')['rows'];public=read(root/'analysis/public_foundation_release.json')
    actions=[('act_early_retry','act_carry','Compact ACT · early'),('act_late_retry','act_carry','Compact ACT · late'),
             ('early_retry10','carry10','Public π0.5 · early'),('late_retry10','carry10','Public π0.5 · late')]
    fig,ax=plt.subplots(figsize=(10.4,5.25));fig.subplots_adjust(.26,.19,.95,.79);fig.patch.set_facecolor('#fcfbf7');ax.set_facecolor('#fcfbf7')
    fig.text(.045,.925,'What does the same recovery maneuver add?',weight='bold',fontsize=21,color='#193e37')
    fig.text(.045,.852,'Each effect compares retry with that motor continuing its own plan on 90 identical physical starts.',fontsize=12,color='#405f55')
    colors=['#087462','#087462','#a15738','#a15738'];rows=[]
    for j,((act,cont,title),color) in enumerate(zip(actions,colors)):
        e=paired([r['goals'][act] for r in base],[r['goals'][cont] for r in base],[r['task'] for r in base])
        lo,hi=e['cluster_ci_points'];mid=e['points'];y=3-j;rows.append(dict(motor=title,**e))
        ax.plot([lo,hi],[y,y],color=color,linewidth=3);ax.plot(mid,y,'o',color=color,ms=9)
        ax.text(min(lo,mid),y+.22,f"{e['a']} retry / {e['b']} carry    Δ {mid:+.1f} pp",fontsize=10,color=color)
    ax.set_xlim(-51,56);ax.set_ylim(-.55,3.65);ax.set_yticks(np.arange(3,-1,-1),[v[2] for v in actions]);ax.tick_params(axis='both',length=0,labelsize=11)
    ax.axvline(0,color='#7d9388',lw=1,zorder=0);ax.set_xticks(np.arange(-40,51,10));ax.grid(axis='x',alpha=.17);ax.set_axisbelow(True);ax.spines[:].set_visible(False)
    ax.set_xlabel('Percentage-point difference in completed LIBERO goals',fontsize=12)
    fig.text(.045,.044,'Intervals resample nine task instructions. Queued-plan timing coincided across motors on '+str(public['common_trigger_tick_by_stage']['early'])+'/90 starts.',fontsize=10,color='#405f55')
    out=root/'reader/evidence'
    for ext in ['png','pdf']:fig.savefig(out/('motor-recovery-effects.'+ext),dpi=170)
    plt.close(fig);save(out/'motor-recovery-effects.json',rows)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);render(p.parse_args().root)
