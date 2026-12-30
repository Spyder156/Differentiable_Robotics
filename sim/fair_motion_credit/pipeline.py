"""Draw the return-training graph with recorded sensor views, mixed states and physical outcomes."""
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR','/dev/shm/aktok-credit-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

from protocol import ROOT, digest, record


INK='#183631'
GREEN='#007b67'
ORANGE='#b9612f'
PALE='#e9f1ec'


def build(root):
    out=root/'reader/figures';out.mkdir(exist_ok=True)
    actor='joint_binary_turn_11';key='spatial_t00_i18_nominal'
    native=root/'native'/actor/(key+'.npz')
    if not native.is_file():
        return
    cases=json.loads((root/'source/release/cases.json').read_text())
    demo=sorted((r for r in cases if r['eligible'] and r['split']=='fit' and r['goals']==[1,0]),key=lambda v:v['id'])[0]
    srcdir=root/'source/branches'
    with np.load(native) as tape:
        ct=tape['candidate_ticks']
        selected=[j for j,t in enumerate(ct) if t>=12 and t in tape['launch']]
        j=selected[0] if selected else 0
        tick=int(ct[j]);fi=int(np.flatnonzero(tape['frames']<=tick)[-1])
        images=[tape['front'][fi],tape['wrist'][fi]]
        seen=int(tape['frames'][fi]);pts=tape['candidate_points'][j].astype(float)
        score=float(tape['utility'][tick]-tape['threshold']);age=int(tape['pre_age'][tick])
    projector=json.loads((root/'models'/(actor+'.json')).read_text())['display_source_pca']
    points=(pts-np.array(projector['mean']))@np.array(projector['basis'])[:2].T
    rc={'font.family':'DejaVu Sans','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False}
    with plt.rc_context(rc):
        fig=plt.figure(figsize=(14,7.9),facecolor='#fafbf7')
        ax=fig.add_axes((0,0,1,1),frameon=False);ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
        def text(x,y,msg,size=12,weight='normal',color=INK):
            return ax.text(x,y,msg,va='top',ha='left',size=size,weight=weight,color=color,linespacing=1.38)
        def panel(x,y,w,h,fill='white'):
            ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.003,rounding_size=.012',
                                        linewidth=.9,facecolor=fill,edgecolor='#a9c1b7'))
        def arrow(a,b,color=GREEN):
            ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=13,linewidth=1.55,color=color))
        def photo(image,x,y,w,h):
            a=fig.add_axes((x,y,w,h));a.imshow(image);a.axis('off')
        text(.035,.965,'Learning when a robot should replace its action plan',24,'bold')
        text(.036,.901,'The geometric clock reads changes in an observed trajectory. Its training label comes from two complete physical futures.',12)
        text(.035,.833,'DEPLOYMENT',10,'bold',GREEN)
        panel(.036,.445,.235,.339)
        text(.049,.764,'Observed history',15,'bold')
        photo(images[0],.049,.577,.090,.125);photo(images[1],.149,.577,.090,.125)
        text(.052,.567,'Exterior',9);text(.154,.567,'Wrist',9)
        text(.049,.521,'12 dual-camera observations\nRobot state, applied controls, instruction',9)
        arrow((.276,.612),(.306,.612))
        panel(.311,.445,.271,.339)
        text(.325,.764,'Plan-conditioned trajectory',15,'bold')
        text(.325,.715,'Image encoder → temporal mixer',10)
        plot=fig.add_axes((.330,.49,.122,.18),facecolor=PALE)
        plot.plot(points[:,0],points[:,1],color=GREEN,linewidth=2)
        plot.scatter(points[:,0],points[:,1],c=['#a0b5a9','#508a74','#005c4c'],s=[35,45,60],zorder=3)
        plot.set_xticks([]);plot.set_yticks([]);plot.margins(.2)
        for edge in plot.spines.values():edge.set_visible(False)
        text(.460,.655,'Three real states\n96 coordinates each\n\nSource PCA view',8.8)
        arrow((.587,.612),(.618,.612))
        panel(.624,.445,.340,.339)
        text(.638,.764,'Renewal and motor execution',15,'bold')
        text(.638,.711,'Signed turn or direct state → scalar score',10)
        text(.638,.660,'Keep the active plan, or ask the same\nmotor for 20 ordered seven-axis commands.',11)
        text(.638,.569,'Apply the next command. Observe again.',10,'bold')
        text(.638,.511,f'Recorded decision: age {age}, score minus cutoff {score:+.2f}',9)
        text(.035,.411,'NATIVE TRAINING SIGNAL',10,'bold',ORANGE)
        panel(.036,.132,.308,.231)
        text(.050,.344,'One matched physical state',14,'bold')
        text(.050,.295,'Same cameras, robot joints, command history\nand active plan at the decision. Both alternatives\nrun until the official goal or timeout.',10)
        arrow((.350,.249),(.388,.249),ORANGE)
        panel(.394,.132,.256,.231)
        text(.408,.344,'Two measured futures',14,'bold')
        text(.408,.290,'Renew now',10,'bold',GREEN);text(.531,.290,'Defer',10,'bold',ORANGE)
        text(.408,.243,f'Control {demo["fork"]}',10);text(.531,.243,f'Control {demo["later"]}',10)
        text(.408,.193,'Goal reached',10);text(.531,.193,'Timed out',10)
        arrow((.654,.249),(.690,.249),ORANGE)
        panel(.697,.132,.267,.231,PALE)
        text(.711,.344,'Credit to the timing path',14,'bold')
        text(.711,.289,'Earlier return − deferred return = +1\nIncrease refresh probability on this history.\nEqual returns give zero terminal gradient.',9.8)
        text(.036,.097,f'Upper record: {key}, control {tick}, camera frame {seen}. Lower record: {demo["id"]}, first exact fitting example by ID with an earlier-only goal.',8.8)
        text(.036,.063,'The primary motor is frozen. Gradients may change the timing observer’s image encoder and temporal mixer. Candidate intervals span 3–20 physical controls.',8.8)
        for ext in ('png','pdf'):
            fig.savefig(out/('pipeline.'+ext),dpi=155 if ext=='png' else None,facecolor=fig.get_facecolor(),
                        metadata={'CreationDate':None,'ModDate':None} if ext=='pdf' else None)
        plt.close(fig)
    record(out/'pipeline.json',dict(live_case=key,live_actor=actor,live_source=digest(native),candidate_tick=tick,
          photo_tick=seen,score_minus_threshold=score,display_variance=sum(projector['fractions'][:2]),source_case=demo['id'],
          source_branches=[digest(srcdir/(demo['id']+'_'+v+'.npz')) for v in ('now','wait')],native_receipt=digest(root/'native/deployment_lock.json')))


if __name__=='__main__':
    build(ROOT)
