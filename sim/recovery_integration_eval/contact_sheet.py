"""Illustrate the three independent native interventions using complete matched families."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import read,save,digest


def draw(root):
    rows=read(root/'analysis/native_test_cases.json')
    def solved(r,a):return r['arms'][a]['success']
    def prefer(r):return hashlib.sha256(('native-recovery-illustration/'+r['id']).encode()).hexdigest()
    categories=[
        ('Successful early recovery','carry','early_retry',lambda r:not solved(r,'carry') and solved(r,'early_retry') and not solved(r,'early_refresh') and r['arms']['carry']['best_stage']<3 and r['arms']['early_retry']['best_stage']==3),
        ('A late retry breaks a held grasp','carry','late_retry',lambda r:solved(r,'carry') and not solved(r,'late_retry') and r['decision_stage']['late']==3),
        ('A fresh ACT query helps','carry','late_refresh',lambda r:not solved(r,'carry') and solved(r,'late_refresh'))]
    arms={'carry':'Original queued ACT','late_retry':'Reference retry','early_retry':'Reference retry','late_refresh':'Fresh ACT query'}
    paragraphs=[];fig,axes=plt.subplots(3,6,figsize=(15.4,8.9))
    fig.set_facecolor('#fcfbf7');fig.subplots_adjust(.036,.066,.973,.85,hspace=.57,wspace=.06)
    fig.text(.036,.954,'Three different effects of changing the active plan',color='#193e37',size=23,weight='bold')
    fig.text(.036,.915,'Native exterior and wrist cameras from three matched starts. Each caption gives the recorded camera tick nearest the requested control.',size=12,color='#405f55')
    for i,(title,a,b,match) in enumerate(categories):
        eligible=sorted([r for r in rows if match(r)],key=prefer);assert eligible
        r=eligible[0];t=r['arms'][b]['fork'];specs=[]
        for col,arm in enumerate((a,b)):
            f=root/'native/test/sealed'/(r['id']+'_'+arm+'.npz')
            with np.load(f) as z:
                ids=z['frames'];rgb=z['rgb'];wr=z['wrist'];ix=[int(np.abs(ids-k).argmin()) for k in (t,min(t+40,int(ids[-1])),int(ids[-1]))]
                ticks=ids[ix].tolist()
                for j,idx in enumerate(ix):
                    ax=axes[i,3*col+j];ax.imshow(rgb[idx]);ax.set_xticks([]);ax.set_yticks([])
                    for spine in ax.spines.values():spine.set_visible(False)
                    ins=ax.inset_axes([.64,.01,.35,.35]);ins.imshow(wr[idx]);ins.set_xticks([]);ins.set_yticks([])
                    for spine in ins.spines.values():spine.set_color('white');spine.set_linewidth(1.)
                    if j==2:caption=('Goal reached' if r['arms'][arm]['success'] else 'Timed out')+' · t'+str(ticks[j])
                    else:caption=('Near fork' if j==0 else 'Later')+' · t'+str(ticks[j])
                    ax.set_xlabel(caption,size=9.5,color='#193e37',labelpad=3)
                specs.append(dict(arm=arm,source=digest(f),true_fork=t,actual_camera_ticks=ticks))
            left=axes[i,3*col].get_position().x0;top=axes[i,0].get_position().y1
            fig.text(left,top+.007,arms[arm],size=11,color='#0f6456' if col else '#394a45',weight='bold')
        location=axes[i,0].get_position()
        fig.text(location.x0,location.y1+.032,title+'  ·  '+r['id'].replace('_',' ')+'   ·   '+str(len(eligible))+' eligible starts',size=13,weight='bold',color='#193e37')
        paragraphs.append(dict(title=title,id=r['id'],eligible_cases=len(eligible),recorded=specs))
    fig.text(.036,.018,'Wrist cameras appear in the inset. Only the exterior camera, measured robot state and demonstrated/reference inputs allowed by each condition inform its motor.',size=10,color='#405f55')
    dest=root/'reader/evidence'
    for ext in ['png','pdf']:fig.savefig(dest/('native-cases.'+ext),dpi=135)
    plt.close(fig);save(dest/'native-cases.json',dict(selection='First SHA-256-ranked start in each displayed post-outcome behavior class, provided for illustration only.',examples=paragraphs))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);draw(p.parse_args().root)
