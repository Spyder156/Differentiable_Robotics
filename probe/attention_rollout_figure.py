"""Plot all held-instruction native depths and their measured physical compute budgets."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from attention_rollout_protocol import NATIVE


def load(path):
    return json.loads(path.read_text())


def figure():
    score=NATIVE/'scores';out=NATIVE/'reader'
    paths=[score/name/'arms.json' for name in ('stock','whole_11','budget','live')]
    if not all(p.exists() for p in paths):return
    out.mkdir(exist_ok=True,parents=True)
    stock,whole,budget,live=[load(p) for p in paths]
    fig,(left,right)=plt.subplots(1,2,figsize=(11.5,5),layout='constrained')
    colors=['#657171','#4b8994','#216c7d','#47946d','#23744b','#a18145','#8b6327']
    arms=['stock','one1_s11','one2_s11','two1_s11','two2_s11','shared1_s11','shared2_s11']
    names=['Original π0.5','One-trained · 1 pass','One-trained · 2 passes','Two-trained · 1 pass','Two-trained · 2 passes','Jointly trained · 1 pass','Jointly trained · 2 passes']
    groups=[(whole|stock)[a+'/held'] for a in arms]
    vals=[r['goals'] for r in groups];y=np.arange(len(vals))
    left.barh(y,vals,color=colors,height=.58)
    for i,row in enumerate(groups):
        left.text(row['goals']+.4,i,f"{row['goals']}/{row['n']}",va='center',fontsize=10)
    left.set_yticks(y,labels=names);left.invert_yaxis();left.set_xlim(0,50)
    left.set_xlabel('Official terminal goals reached');left.set_title('Ordered motor refinement',loc='left',fontweight='bold')
    series=[('fixed5','Fixed 5'),('fixed8','Fixed 8'),('fixed10','Fixed 10'),
            ('schedule_refresh','Fixed opportunity'),('direct_refresh','Direct state'),('turn_refresh','Signed turn')]
    data=[(budget|live)[s+'/held'] for s,_ in series]
    x=np.arange(len(data));goal=[e['goals'] for e in data];calls=[e['pi_per100'] for e in data]
    right.bar(x,goal,width=.6,color=['#acc4c8']*3+['#719ba4','#a18145','#23744b'])
    for i,r in enumerate(data):right.text(i,r['goals']+.5,str(r['goals']),ha='center',fontsize=9)
    right.set_ylim(0,50);right.set_ylabel('Official goals reached (44 starts)')
    right.set_xticks(x,labels=[n for _,n in series],rotation=28,ha='right')
    right.set_title('Compute on actual completed trajectories',loc='left',fontweight='bold')
    ax=right.twinx();ax.plot(x,calls,'o--',color='#753957',linewidth=1.5,ms=5,label='π calls / 100 controls')
    ax.set_ylabel('π calls per 100 controls',color='#753957');ax.tick_params(axis='y',color='#753957')
    ax.set_ylim(0,max(calls)*1.28)
    for axis in (left,right):
        axis.spines[['top','right']].set_visible(False);axis.tick_params(length=0)
    ax.spines['top'].set_visible(False)
    for suffix in ('png','pdf'):
        fig.savefig(out/('native-compute.'+suffix),dpi=180,bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':figure()
