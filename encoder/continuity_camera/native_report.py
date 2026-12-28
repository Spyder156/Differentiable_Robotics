"""Publication of the paired intervention-trained camera study, with independent raw references."""
import argparse,json
from pathlib import Path
import numpy as np
from report import effect
from native_examples import chart

NAMES={'native_frozen':'Original frozen v1c','native_no_targets':'Action + optical','native_command':'Command averages','native_real':'Realized endpoints','native_shuffled':'Outcomes from another state'}
COMPS=(('native_real','native_no_targets'),('native_real','native_shuffled'),('native_real','native_command'),('native_real','native_frozen'),('native_command','native_no_targets'))
KEYS=('accuracy','eef_mm','jaw_mm','conditional_eef_mm','conditional_jaw_mm','prior_eef_mm','prior_jaw_mm','cond_xyz_mse','cond_jaw_mse','prior_xyz_mse','prior_jaw_mse','optical','arm_ratio','jaw_ratio')
def digest(p):
    import hashlib
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())
def boot(delta):
    v=np.asarray(delta);rg=np.random.default_rng(70112);bs=v[rg.integers(len(v),size=(6000,len(v)))].mean(1)
    return dict(delta=float(v.mean()),CI=np.percentile(bs,[2.5,97.5]).tolist(),task_count=len(v),per_task=v.tolist())
def fmt(q):return f"{q['delta']:+.3f} [{q['CI'][0]:+.3f}, {q['CI'][1]:+.3f}]"
def table(headers,rows):return '<div class="scroll"><table><thead><tr>'+''.join(f'<th>{c}</th>' for c in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{i}</td>' for i in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def build(base):
    root=base/'native_training';done=read(root/'complete.json');locked=read(root/'fit_lock.json');split=read(root/'split.json')
    data={};demo={};ids={}
    for m in NAMES:
        for s in (11,22,33):
            tag=f'{m}_{s}';p=root/'physical'/(tag+'_endpoint.json');d=root/'evaluation'/(tag+'_fixed.json');pt=root/'models'/(tag+'.pt')
            assert digest(p)==done['physical'][tag] and digest(d)==done['demo'][tag] and digest(pt)==locked['arms'][tag]['fixed_sha']
            rec=read(p)['rows'];assert len(rec)==148*2*2
            with np.load(root/'physical'/(tag+'_exact.npz')) as a:
                assert a['absolute'].shape==(148,2,2,7,11) and a['conditional'].shape==(148,2,2,7,4) and np.isfinite(a['absolute']).all() and np.isfinite(a['conditional']).all()
            demo[m,s]=read(d)['results']
            for cohort in ('fresh','novel10','familiar','heldsix','same_task_validation'):
                for t in (4,8):
                    for v in ('clean','shift'):
                        tmp={}
                        for item in rec:
                            if item['horizon']!=t or item['view']!=v:continue
                            eligible=(cohort=='fresh' and item['part']=='test') or (cohort=='novel10' and item['part']=='test' and item['suite']=='10') or (cohort=='familiar' and item['part']=='test' and item['suite']!='10') or (cohort=='heldsix' and item['part']=='validation') or (cohort=='same_task_validation' and item['part']==cohort)
                            if eligible:tmp.setdefault((item['suite'],item['task']),[]).append(item)
                        ids[cohort]=[f'{a}/{b}' for a,b in sorted(tmp)]
                        data[m,s,cohort,t,v]={k:np.array([np.mean([r[k] for r in tmp[q]]) for q in sorted(tmp)]) for k in KEYS}
    stats={};diff={};demod={};demo_mean={}
    def vec(m,c,t,v,k):return np.mean([data[m,s,c,t,v][k] for s in (11,22,33)],0)
    for m in NAMES:
        stats[m]={};demo_mean[m]={}
        for coh in ids:
            stats[m][coh]={}
            for t in (4,8):
                for v in ('clean','shift'):
                    row={k:float(vec(m,coh,t,v,k).mean()) for k in KEYS}
                    for met in ('xyz','jaw'):
                        row['conditional_'+met+'_R2']=1-row['cond_'+met+'_mse']/row['prior_'+met+'_mse']
                    stats[m][coh][str(t)+v]=row
        for part in ('validation','familiar','withheld'):
            dest=demo_mean[m][part]={}
            for v in ('clean','jitter'):
                dest[v]={k:float(np.mean([demo[m,s][part]['motor'][v]['macro'][k] for s in (11,22,33)])) for k in ('F1','mae','event_AP','vision_MAE','vision_AP','optical','physical','phys_optical')}
            dest['state']={k:float(np.mean([demo[m,s][part]['state'][k] for s in (11,22,33)])) for k in ('entropy_rank','variance','centered_cka')}
    for a,b in COMPS:
        key=a+'-'+b;diff[key]={};demod[key]={}
        for c in ids:
            diff[key][c]={}
            for t in (4,8):
                for v in ('clean','shift'):
                    out=diff[key][c][str(t)+v]={k:boot(vec(a,c,t,v,k)-vec(b,c,t,v,k)) for k in KEYS}
                    for k in ('accuracy','eef_mm','jaw_mm'):
                        out[k]['seed_delta']=[float((data[a,s,c,t,v][k]-data[b,s,c,t,v][k]).mean()) for s in (11,22,33)]
        for c in ('familiar','withheld'):
            demod[key][c]={k:effect(demo,a,b,c,'clean',k) for k in ('F1','mae','vision_MAE','vision_AP','optical','phys_optical')}
    (root/'summary.json').write_text(json.dumps(dict(physical_means=stats,demo_means=demo_mean,native_differences=diff,demo_differences=demod,task_groups=ids,completion=done),indent=1))
    css='''<style>*{box-sizing:border-box}body{margin:0;font:16px/1.5 system-ui,sans-serif;color:#172e31;background:#f7f5ef}main{max-width:1150px;margin:auto;padding:4vw}header{border-top:5px solid #10786c}h1{font-size:clamp(2.5rem,5.5vw,4.3rem);letter-spacing:-.05em;line-height:1.08}h2{margin-top:2.1em}p,li{max-width:85ch}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;background:#fffdf7;font-size:.88rem}td,th{padding:.55em;text-align:right;border-bottom:1px solid #d4ddd7}td:first-child,th:first-child{text-align:left}th{background:#dfebe5}img{width:100%;max-width:890px}a{color:#076c66}figcaption{font-size:.88rem}</style>'''
    html='<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Teaching INERTIA with physical interventions</title>'+css+'<main><header><h1>Teaching INERTIA with physical interventions</h1><p>At an identical robot state, what should change in the camera embedding when the gripper closes or the arm moves? We trained the actual last visual transformer block using measured action branches, then froze it and asked an independently fitted model to recover the action and physical movement from two exterior images.</p></header>'
    all8=stats['native_real']['fresh']['8clean'];b=diff['native_real-native_no_targets']['fresh']['8clean'];sh=diff['native_real-native_shuffled']['fresh']['8clean'];md=demod['native_real-native_no_targets']['withheld']
    html+=f'<ul><li>At 8 controls on 40 independent native starts, the realized-outcome camera identified the exact primitive on {all8["accuracy"]*100:.1f}% of the seven-choice cases. Its accuracy change versus action and optical training was {fmt(b["accuracy"])}. Intervals resample the 20 instructions, pairing all branches, starts and seeds.</li><li>Relative to training with a different state’s measured result for the very same command, the matched change was {fmt(sh["accuracy"])} for exact primitive identity, {fmt(sh["eef_mm"])} mm for hand displacement error, and {fmt(sh["jaw_mm"])} mm for jaw error. Lower errors are favorable.</li><li>On the ten excluded demonstration instructions, the independently recorded motor action targets gave a paired standardized MAE difference of {fmt(md["mae"])} and command-switch F1 difference of {fmt(md["F1"])} versus action and optical training.</li></ul>'
    html+='<figure><img src="../native-fork.jpg" alt="Matched native exterior views after hold, jaw and arm branches"><figcaption>Actual recorded branches from the same simulator state. One native state supplies all seven possible outcomes, and the one-pixel perturbation supplies an optically different picture of the same state.</figcaption></figure>'
    html+=chart(root,NAMES,split)
    html+='<h2>Which signal changes the camera?</h2><p>All arms start from the same v1c exterior camera and seed-specific causal motor. The original frozen control updates the motor. The action and optical baseline also updates block twelve, final normalization and both image heads. Its source labels are ordinary demonstration actions. The other three cameras add a forward correspondence loss that matches a proposed command at a given start to the resulting exterior image among seven physically realized alternatives. Their second loss predicts continuous XYZ and jaw changes from the two image encodings.</p><ul><li><strong>Command averages.</strong> The continuous target is the typical source result for that command and horizon.</li><li><strong>Realized endpoints.</strong> The target includes the actual state-specific deviation from the typical source result. It comes from simulator measurements during training.</li><li><strong>Outcomes from another state.</strong> The continuous target comes from a different source start executing the identical command for the same number of controls. This preserves the commanded act and marginal target distribution while breaking physical correspondence.</li></ul><p>Every trained camera sees identical native examples, ordinary demonstrations and optical shifts across conditions within a seed. No branch, target pose, goal image, oracle action or contact label enters the deployed frame encoder. A separate frozen linear probe sees starting and reached pictures. A second, explicitly action-aware probe is told which primitive was executed so it can estimate outcome variations beyond the mean response to that primitive.</p>'
    ds=split['demo_stats'];html+=f'<p>Training used 192 native starts on 24 source instructions and {ds["train"]["windows"]} ordinary action windows. Six entire source instructions were withheld for validation, contributing 60 native starts. The final native set supplied 40 different starts on 20 instructions, including ten starts on five long-horizon instructions. Matched 600-update fits used seeds 11, 22 and 33. Independent demonstration testing used {ds["familiar"]["windows"]} familiar windows and {ds["withheld"]["windows"]} windows on all ten separately supervised long-horizon instructions. All 340 native fork-state fingerprints are distinct. The 40 physical test states share no exact state fingerprint with the 300 source states. Native captures are historical and have been assessed in earlier studies.</p>'
    for cohort,title in [('fresh','40 independent native starts'),('novel10','Ten native starts on five excluded instructions'),('heldsix','Source qualification on six held-out instructions'),('same_task_validation','48 other starts from training instructions')]:
        html+='<h2>'+title+'</h2>'
        for t in (4,8):
            html+=f'<h3>After {t} native controls</h3>'+table(['Camera training','Clean action accuracy ↑','Shifted accuracy ↑','Arm error, mm ↓','Jaw error, mm ↓','Action-aware XYZ R² ↑','Action-aware jaw R² ↑'],[[NAMES[m]]+[f'{x:.3f}' for x in (stats[m][cohort][str(t)+'clean']['accuracy'],stats[m][cohort][str(t)+'shift']['accuracy'],stats[m][cohort][str(t)+'clean']['eef_mm'],stats[m][cohort][str(t)+'clean']['jaw_mm'],stats[m][cohort][str(t)+'clean']['conditional_xyz_R2'],stats[m][cohort][str(t)+'clean']['conditional_jaw_R2'])] for m in NAMES])
    s0=stats['native_frozen']['fresh']['8clean']
    html+=f'<h3>State-specific variation beyond the known command</h3><p>Given the executed action and the eight-control horizon, predicting its source-average response gives {s0["prior_eef_mm"]:.3f} mm mean hand error and {s0["prior_jaw_mm"]:.3f} mm mean jaw error on the 40 independent starts. The table tests whether the actual images reveal local dynamics beyond this strong action-only reference.</p>'+table(['Camera objective','Known action + images · hand mm ↓','Known action + images · jaw mm ↓','Hand change from action-only mm','Jaw change from action-only mm'],[[NAMES[m]]+[f'{v:.3f}' for v in [stats[m]['fresh']['8clean']['conditional_eef_mm'],stats[m]['fresh']['8clean']['conditional_jaw_mm'],stats[m]['fresh']['8clean']['conditional_eef_mm']-s0['prior_eef_mm'],stats[m]['fresh']['8clean']['conditional_jaw_mm']-s0['prior_jaw_mm']]] for m in NAMES])
    html+='<p>Action-aware R² measures error relative to using the average measured source displacement for that command. Zero is the command-average reference. Both the action identity and the reached image are available to this particular conditional probe. Only images are available for the seven-way and absolute displacement readouts.</p>'
    html+='<h2>Transfer to human demonstrations</h2>'
    for part,title in [('familiar','Familiar source instructions on separate demonstrations'),('withheld','Ten excluded long-horizon instructions')]:
        html+='<h3>'+title+'</h3>'+table(['Camera training','Arm MAE ↓','Switch F1 ↑','Visual ridge MAE ↓','Visual ridge switch AP ↑','Optical RMS','Physical / optical','State rank'],[[NAMES[m]]+[f'{x:.3f}' for x in [*[demo_mean[m][part]['clean'][k] for k in ('mae','F1','vision_MAE','vision_AP','optical','phys_optical')],demo_mean[m][part]['state']['entropy_rank']]] for m in NAMES])
    html+='<h2>Which comparisons distinguish realized motion from command identity?</h2>'+table(['Eight-control paired contrast','Accuracy Δ','Hand error Δ (mm)','Jaw error Δ (mm)','Action-aware hand error Δ (mm)'],[[NAMES[a]+' minus '+NAMES[b]]+[fmt(diff[a+'-'+b]['fresh']['8clean'][k]) for k in ('accuracy','eef_mm','jaw_mm','conditional_eef_mm')] for a,b in COMPS])
    html+='<p>Primitive decoding, displacement estimation, expert action prediction and closed-loop task completion have different targets. These comparisons quantify the first three. A camera that decodes the commanded primitive well can still miss state-specific movement variability; the shuffled comparator and action-aware residual readout test that distinction directly.</p><p><a href="summary.json">All metric values and paired intervals</a> · <a href="split.json">Exact 24/6 split and native manifest</a> · <a href="fit_lock.json">Camera freeze</a> · <a href="source_probe_lock.json">Independent probe freeze</a> · <a href="../code/NATIVE_TRAIN_PROTOCOL.md">Registered protocol</a> · <a href="../index.html">Return to the temporal consistency study</a></p></main></html>'
    (root/'index.html').write_text(html)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();build(a.root)
