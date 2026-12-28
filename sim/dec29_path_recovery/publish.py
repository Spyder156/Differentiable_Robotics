"""Prepare native-rollout readers, source PCA slices and a concise scientific report."""
import argparse,base64,io,json
from pathlib import Path
import numpy as np
from PIL import Image
from protocol import sha

LABEL={'direct':'Direct history','signed2':'Restricted signed 2D','full_tangent':'Full signed change','forecast_direct':'Forecast + direct','forecast_tangent':'Forecast + full change'}

def images(root,key):
    full=root/'witness'/(key+'.npz');width=12 if full.is_file() else 4;sheet=Image.new('RGB',(width*128,6*128),'white')
    with np.load(root/'observations'/(key+'.npz')) as f:
        for j,t in enumerate((31,33,35,38)):sheet.paste(Image.fromarray(f['rgb'][t]),(128*j,0))
    with np.load(root/'outcomes'/(key+'.npz')) as d:
        if full.is_file():
            with np.load(full) as w:
                assert np.array_equal(w['native_hashes'],d['native_hashes']) and np.array_equal(w['pay'],d['pay'])
                assert np.array_equal(w['rgb'][:,::3],d['frames'])
                pics=w['rgb']
        else:pics=d['frames']
        for j in range(5):
            for i in range(width):sheet.paste(Image.fromarray(pics[j,i]),(i*128,(j+1)*128))
    b=io.BytesIO();sheet.save(b,'JPEG',quality=75,optimize=True)
    return dict(witness=full.is_file(),image=base64.b64encode(b.getvalue()).decode())

def fig(root,r,plan):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    photo=plan['cases'][0]['key'];x=np.load(root/'observations'/(photo+'.npz'));w=np.load(root/'witness'/(photo+'.npz'))
    figure=plt.figure(figsize=(12.6,7.6),layout='constrained');grid=figure.add_gridspec(2,4,height_ratios=[1,1])
    shots=[x['rgb'][31],x['rgb'][38],w['rgb'][0,-1],w['rgb'][3,-1]]
    for i,(im,label) in enumerate(zip(shots,['First retry opportunity','Fourth opportunity if waiting','Continue to native endpoint','Retry at tick 5 to endpoint'])):
        ax=figure.add_subplot(grid[0,i]);ax.imshow(im);ax.set_axis_off();ax.set_title(label,loc='left',fontsize=10)
    for j,tag in enumerate(('source_scene','new_task')):
        ax=figure.add_subplot(grid[1,2*j:2*j+2]);methods=list(LABEL);vs=[r['policies'][tag]['full_'+z+'_ensemble']['placed'] for z in methods]
        ax.barh(range(5),vs,color=['#47656c','#9aab9f','#176d64','#7c8a9f','#2e7769']);ax.set(yticks=range(5),yticklabels=[LABEL[k] for k in methods],xlim=(0,96),xlabel='Native placements out of 96 at exactly 48 retries',title='Fresh source-task layouts' if j==0 else 'Unseen task with two mugs and two plates')
        for i,v in enumerate(vs):ax.text(v+1,i,str(v),va='center',fontsize=9)
        ax.invert_yaxis();ax.spines[['top','right']].set_visible(False)
    figure.suptitle('Training full motion paths on measured recovery outcomes',fontsize=17,fontweight='bold',x=.03,ha='left')
    figure.supxlabel('240 source attempts with all five physical alternatives · 4 decision opportunities · 3 training seeds per model · 960 fresh native branches',fontsize=9)
    for ext in ('pdf','png'):figure.savefig(root/('native_recovery.'+ext),dpi=155,bbox_inches='tight',facecolor='#f7f8f4')
    plt.close(figure)

def pct(v):return f"{100*v['mean']:+.1f} pp [95% {100*v['ci95'][0]:+.1f}, {100*v['ci95'][1]:+.1f}]"

def main(root):
    r=json.loads((root/'results.json').read_text());plan=json.loads((root/'protocol.json').read_text());native=json.loads((root/'native_matrix.json').read_text())
    lookup={(a['cohort'],a['id'],a['model']):[a['choice'],a['fund_guard']] for a in map(json.loads,(root/'choices.jsonl').read_text().splitlines())}
    names=['full_'+a+'_ensemble' for a in LABEL]+['quarter_'+a+'_ensemble' for a in LABEL]
    examples=[]
    for c in plan['cases']:
        k=c['key'];examples.append(dict(id=k,group=c['group'],rep=c['rep'],family=c['family'],data=images(root,k),pay=native['outcomes'][k],steps=native['steps'][k],policy={n:lookup[c['family'],k,n] for n in names}))
    compact={};contr={}
    for tag,vv in r['policies'].items():
        compact[tag]={}
        for k,v in vv.items():
            if not (k.endswith('ensemble') or k=='alternating_fixed5'):continue
            item=dict(placed=v['placed'],calls=v['calls'],at5=v['success_same_ids_force']['5'],time_counts=v['choice_counts'],guard=v['guard_last'])
            if k.endswith('ensemble'):item['seed']=[vv[k.replace('ensemble',str(s))]['placed'] for s in (11,22,33)]
            compact[tag][k]=item
        contr[tag]={k:v['total'] for k,v in r['comparisons'][tag].items()}
    head=[]
    for tag,label in [('source_scene','fresh source-task layouts'),('new_task','the held-out left-plate task')]:
        v=compact[tag];head.append(f"On {label}, the full-vector gate placed {v['full_full_tangent_ensemble']['placed']}/96 mugs and its matched direct gate placed {v['full_direct_ensemble']['placed']}/96. With a learned two-tick forecast, the pair placed {v['full_forecast_tangent_ensemble']['placed']} and {v['full_forecast_direct_ensemble']['placed']}, respectively.")
    notes=dict(historical='Legacy 96-trial timing cohort. Its outcomes were examined in previous studies. The new policies were frozen before scoring this comparison.',
        source_scene='Ninety-six new trials with 24 separately perturbed mug/plate configurations from 12 archived simulator initial states of the source task. Primary intervals resample those 12 native initial states.',
        new_task='Ninety-six new trials on a different official task, with two mugs and two plates. Its 24 native initial states and their four disturbances form the uncertainty clusters.')
    verify='Three seeds per implementation and data size. The 192 prospective trials cover 960 branch outcomes. All return matrices and funded decisions are available in outcome_matrix.csv and policy_matrix.csv.'
    fq={}
    for tag,pred in r['forecast'].items():
        fq[tag]={}
        for size in ['full','quarter']:
            fq[tag][size]={}
            for kind in ['forecast_direct','forecast_tangent']:
                vv=[pred[f'{size}_{kind}_{seed}'] for seed in (11,22,33)]
                loss=np.mean([q['predicted_mse']['mean'] for q in vv]);carry=np.mean([q['carry_mse']['mean'] for q in vv])
                fq[tag][size][kind]=float(100*(1-loss/max(carry,1e-10)))
    transfer=compact['new_task']
    geo=transfer['full_full_tangent_ensemble']
    direct=transfer['full_direct_ensemble']
    explanation=(f"On the held-out task, the direct policy used {direct['time_counts'][1]} of its 48 retries at the first opportunity. "
        f"The geometric policy used {sum(geo['time_counts'][1:3])} of 48 at the first two opportunities. "
        f"When the same {geo['calls']} episodes selected by geometry were retried at tick 5, placements increased from {geo['placed']} to {geo['at5']}. "
        f"Alternating which episodes received a tick-5 retry placed {transfer['alternating_fixed5']['placed']}. "
        "The measured alternatives show that early intervention cost placements on this task, even though the mixer received gradients from the branch outcomes.")
    packet=dict(fq=fq,r=compact,c=contr,oracle=r['oracle'],examples=examples,traces=json.loads((root/'trace.json').read_text()),headline=' '.join(head)+' '+explanation,notes=notes,verification=verify)
    html=Path(__file__).with_name('viewer.html').read_text().replace('__PATH__',json.dumps(packet,separators=(',',':')).replace('</','<\\/'))
    (root/'index.html').write_text(html)
    lines=['# Recovery decisions from full motion paths','',' '.join(head),'',explanation,'','Each 96-episode cohort had a budget of exactly 48 retries. We calibrated the intervention thresholds on 64 separate source episodes without using their outcomes. The simulator executed every alternative from the same physical prefix. Eight prespecified camera examples include a second independent execution through the final release and retreat.','']
    for tag,label in [('source_scene','Fresh source-task layouts'),('new_task','Fresh official task'),('historical','Previously examined native cohort')]:
        lines+=['## '+label,'',notes[tag],'','| Readout | Full data, three seeds | Full ensemble | 60-example ensemble | Same chosen attempts at fixed tick 5 |','|---|---:|---:|---:|---:|']
        for m in LABEL:
            v=compact[tag]['full_'+m+'_ensemble'];q=compact[tag]['quarter_'+m+'_ensemble'];lines.append(f"| {LABEL[m]} | {', '.join(map(str,v['seed']))} | {v['placed']}/96 | {q['placed']}/96 | {v['at5']}/96 |")
        c=r['comparisons'][tag];a=c['full_full_tangent_ensemble__minus__full_direct_ensemble'];b=c['full_forecast_tangent_ensemble__minus__full_forecast_direct_ensemble']
        lines+=['',f"Full geometry minus the direct readout was {pct(a['total'])}. Holding each method’s selected episodes at tick 5 gives a selection contribution of {pct(a['selection_at_fixed5'])}; the remaining timing contribution was {pct(a['timing_surplus'])}. The matched forecast pair differed by {pct(b['total'])}.",
          '',f"The original frozen 2D model transferred from two-mug endpoint training placed {compact[tag]['legacy2_ensemble']['placed']}/96. Alternating funding with a uniform retry at tick 5 placed {compact[tag]['alternating_fixed5']['placed']}/96. The native returns changed with the retry time in {r['oracle'][tag]['outcome_sensitive_to_retry_time']}/96 cases; the perfect-information ceiling at the same funding was {r['oracle'][tag]['funded_joint_oracle']}/96.",'']
    ranks=json.loads((root/'dimensionality.json').read_text());tag='new_task';ranges={k:np.median([ranks[f'full_{k}_{s}'][tag]['within_path']['effective_rank'] for s in (11,22,33)]) for k in LABEL}
    lines+=['## Forecast fidelity','']
    for tag,label in [('source_scene','new source-task layouts'),('new_task','the new task')]:
        vals=fq[tag]['full'];lines.append(f"On {label}, learned two-tick prediction changed squared error relative to carrying the previous velocity by {vals['forecast_direct']:+.1f}% improvement for direct readout and {vals['forecast_tangent']:+.1f}% for geometric readout. Values compare each predictor against persistence in its own fixed checkpoint coordinates, across all 37 measured source-style forecast targets per episode.")
    lines+=['','## What was learned','',f"The mixer emits 64 coordinates. On the transfer task, within-path effective rank (median across seeds) was {ranges['direct']:.1f} for the direct model, {ranges['full_tangent']:.1f} for full geometry, {ranges['forecast_direct']:.1f} for the direct forecast and {ranges['forecast_tangent']:.1f} for forecast geometry. The decision operator is full-dimensional even when the learned trajectories occupy fewer effective dimensions.",
       '','Direct and full-vector heads each have 147,537 trainable parameters; both forecast variants have 159,985. Training used full-trajectory expected return and a separate counterfactual retry advantage at each opportunity. Future prediction was supervised from observed two-tick source changes; the deployed model receives only causal input.',
       '','The gate controls a shared recovery primitive that uses simulator grasp and plate targets for actuation. Outcomes quantify timing and selection for that actuator. One held-out official task, four opportunities after closure and finite physical states limit generalization. Source feature extraction uses BF16 at the frozen INERTIA backbone. The encoder itself was not retrained in this study.',
       '','[Interactive native and latent replays](index.html) · [Standalone figure](native_recovery.pdf) · [Native return matrix](outcome_matrix.csv) · [Policy matrix](policy_matrix.csv) · [All estimates](results.json)']
    if (root/'credit_audit.json').is_file():
        audit=json.loads((root/'credit_audit.json').read_text())['models'];z=audit['full_full_tangent_11']
        lines+=['','## Boundary credit','',f"With only the measured path-return objective enabled, all four timing scores transmitted nonzero source gradients. For seed 11, the original full-geometry mixer had recurrent-weight gradient norm {z['mixer_recurrence_grad']:.5f}, and {z['nonzero_pair_gradient_coordinates']:,} of 2,016 oriented-plane input components received a nonzero gradient. This establishes a training signal for boundaries. It does not establish a placement advantage over the direct gate.",'','[Source-only gradient audit](credit_audit.json)']
    (root/'FINDINGS.md').write_text('\n'.join(lines)+'\n');fig(root,r,plan);print('reader',len(html),'bytes',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);main(p.parse_args().root)

