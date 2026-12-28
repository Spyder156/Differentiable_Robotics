"""Generate a self-contained study page and exact task-paired intervals from verified outputs."""
import argparse, base64, hashlib, html, io, json, math
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from event_figure import event_figure
from branch_report import section as physical_section
from use_report import use_section

NAMES={'frozen':'Frozen INERTIA','clean':'Action · clean','augment':'Action · pixel shifts','signal':'Preserve increments','signal_optical':'Preserve + same time','uniform':'All time steps','selective':'Same physical time','uniform3':'All time steps ×3','selective3':'Same physical time ×3'}
LABEL={'mae':'Arm MAE ↓','F1':'Switch F1 ↑','event_AP':'Switch AP ↑','near_AP':'Near-time AP ↑','grip_accuracy':'Gripper sign ↑','vision_MAE':'Camera-only arm MAE ↓','vision_AP':'Camera-only switch AP ↑','optical':'1 px RMS ↓','physical':'Physical step RMS','event_physical':'At switch RMS','ordinary_physical':'Other steps RMS','phys_optical':'Physical / 1 px ↑','turn':'Mean turn, °'}
def read(p):return json.loads(p.read_text())
def f(x,n=3):return '—' if x is None or not np.isfinite(x) else f'{x:.{n}f}'
def effect(data,mode,base,split,view,key):
    row=[]
    for seed in (11,22,33):
        a=data[mode,seed][split]['motor'][view]['task'];b=data[base,seed][split]['motor'][view]['task']
        row.append([a[k][key]-b[k][key] if a[k].get(key) is not None and b[k].get(key) is not None else np.nan for k in sorted(a,key=int)])
    x=np.array(row);x=x[:,np.isfinite(x).all(0)];per=x.mean(0)
    if not len(per):return None
    rng=np.random.default_rng(8854);bs=per[rng.integers(len(per),size=(5000,len(per)))].mean(1)
    return dict(delta=float(per.mean()),CI=np.percentile(bs,[2.5,97.5]).tolist(),n_task=len(per),seed_deltas=x.mean(1).tolist())
def example(h):
    lock=read(h/'data_lock.json');rows=lock['plan'];i=next(i for i,r in enumerate(rows) if r['part']=='withheld')
    row=rows[i];task=row['task'];j=sum(r['task']==task for r in rows[:i]);fn=h.parent/'dec29_joint_pixels/shards'/f'task_{task}.npz'
    with np.load(fn) as d:frames=d['rgb'][j];a=d['actions'][j];prev=d['prev'][j][4:]
    signed=np.flatnonzero((a[:,-1]>=0)!=(prev[:,-1]>=0));k=int(signed[0])+4 if len(signed) else 13
    t=row['start']-4+k;dig=hashlib.sha256(f"force-camera-nuisance/withheld/{row['ep']}/{t}".encode()).digest()
    dy,dx=((-1,0),(1,0),(0,1),(0,-1))[dig[0]%4];fr=frames[k];sh=fr[(np.arange(224)-dy).clip(0,223)[:,None],(np.arange(224)-dx).clip(0,223)[None,:],:]
    diff=np.clip(np.abs(sh.astype(int)-fr.astype(int))*5,0,255).astype('uint8')
    sheet=Image.new('RGB',(900,258),'#f2eee4');draw=ImageDraw.Draw(sheet)
    for n,(p,caption) in enumerate(zip([frames[k-1],fr,sh,diff],['Previous physical time','Current physical time',f'Same time, shift ({dx},{dy})','Absolute RGB difference ×5'])):
        sheet.paste(Image.fromarray(p),(n*225,0));draw.text((n*225+5,232),caption,fill='#1e2f33')
    buf=io.BytesIO();sheet.save(buf,'JPEG',quality=89);(h/'optical-example.jpg').write_bytes(buf.getvalue())
    return f"First withheld window, task {task}, demonstration {row['ep']}, native frame {t}. " + ('The displayed physical time contains a demonstrated gripper command switch.' if len(signed) else 'Frame 13 was chosen because this window contains no demonstrated command switch.')
def generate(h):
    data={};modes=[]
    for mode in NAMES:
        files=[h/'evaluation'/f'{mode}_{s}_fixed.json' for s in (11,22,33)]
        if not all(p.exists() for p in files):continue
        modes.append(mode)
        for s,p in zip((11,22,33),files):data[mode,s]=read(p)['results']
    if set(('frozen','clean','augment','uniform','selective'))-set(modes):raise ValueError('incomplete primary')
    previous=[('augment','clean'),('augment','frozen'),('uniform','augment'),('selective','augment'),('selective','uniform')]
    if 'signal_optical' in modes:previous += [('signal','augment'),('signal_optical','selective'),('signal_optical','signal')]
    if 'uniform3' in modes:previous += [('uniform3','uniform'),('selective3','selective'),('selective3','uniform3')]
    contrasts={}
    for a,b in previous:
        contrasts[f'{a}-{b}']={p:{v:{k:effect(data,a,b,p,v,k) for k in LABEL} for v in ('clean','jitter')} for p in ('familiar','withheld')}
    (h/'paired_intervals.json').write_text(json.dumps(contrasts,indent=1))
    def mean(mode,p,v,k):
        return np.mean([data[mode,s][p]['motor'][v]['macro'][k] for s in (11,22,33)])
    def table(header,body):
        return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+str(x)+'</th>' for x in header)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(c)+'</td>' for c in row)+'</tr>' for row in body)+'</tbody></table></div>'
    def motor(p,v,keys):
        return table(['Camera training']+[LABEL[k] for k in keys],[[NAMES[m]]+[f(mean(m,p,v,k)) for k in keys] for m in modes])
    def ranks(p,cat):
        return table(['Camera training','Entropy rank','Participation rank','Top 3 variance','Total variance','Original centered CKA'],[[NAMES[m]]+[f(np.mean([data[m,s][p][cat][k] for s in (11,22,33)])) for k in ('entropy_rank','participation','top3_share','variance','centered_cka')] for m in modes])
    def delta(p,v,k,a,b):
        q=contrasts[a+'-'+b][p][v][k];return f"{q['delta']:+.3f} [{q['CI'][0]:+.3f}, {q['CI'][1]:+.3f}]"
    def comp(p):
        return table(['Paired comparison','Switch F1 Δ','Arm MAE Δ','1 px RMS Δ','Physical / 1 px Δ','Vision-only arm MAE Δ'],[
            [NAMES[a]+' minus '+NAMES[b]]+[delta(p,'clean',k,a,b) for k in ('F1','mae','optical','phys_optical','vision_MAE')] for a,b in previous])
    controls=table(['Seed','Uniform coefficient','Same-time coefficient','Camera gradients at first step · action-only, all-time, same-time'],[
        [s,f(read(h/'models'/f'gradient_{s}.json')['weights']['uniform'],2),f(read(h/'models'/f'gradient_{s}.json')['weights']['selective'],2),
         ' / '.join(f(read(h/'models'/f'{m}_{s}.json')['gradients'][0]['grad']['transformer'],2) for m in ('augment','uniform','selective'))] for s in (11,22,33)])
    selected=table(['Mode','Source-validation choice by seed (updates)'],[[NAMES[m],' / '.join(str(read(h/'models'/f'{m}_{s}.json')['chosen']) for s in (11,22,33))] for m in modes])
    cap=example(h);sections=''
    for p,title in [('withheld','Ten withheld instructions'),('familiar','Thirty familiar instructions, independent episodes')]:
        sections+=f'<section><h2>{title}</h2><h3>Commands on the recorded exterior view</h3>'+motor(p,'clean',['mae','grip_accuracy','F1','event_AP','near_AP'])+'<h3>Commands under independently assigned one-pixel camera shifts</h3>'+motor(p,'jitter',['mae','grip_accuracy','F1','event_AP','near_AP'])+'<h3>Camera responses in source-normalized units</h3>'+motor(p,'clean',['optical','physical','event_physical','ordinary_physical','phys_optical','turn'])+'<h3>Information available to an independently fitted camera-only readout</h3>'+motor(p,'clean',['vision_MAE','vision_AP'])+'<h3>Frame representation</h3>'+ranks(p,'state')+'<h3>Frame increments</h3>'+ranks(p,'velocity')+'<h3>Matched effects with 95% task bootstrap intervals</h3>'+comp(p)+'</section>'
    facts=read(h/'data_lock.json');cos=min(t['min_source_cos'] for t in facts['tasks'].values())
    html_doc='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Training INERTIA to preserve action events</title><style>*{box-sizing:border-box}body{margin:0;background:#f7f5ef;color:#152b30;font:16px/1.5 system-ui,sans-serif}main{max-width:1180px;margin:auto;padding:4vw}header{border-top:5px solid #007d70}h1{line-height:1.08;max-width:930px;margin:.65em 0;font-size:clamp(2.4rem,6vw,4.3rem);letter-spacing:-.045em}h2{font-size:1.85rem;margin-top:2.4em}h3{margin-top:1.55em}p,li{max-width:87ch}figure{margin:2rem 0}img{width:100%;max-width:900px}figcaption{font-size:.88rem;color:#39575c}.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:.89rem;background:#fffef9}td,th{text-align:right;border-bottom:1px solid #d3dbd7;padding:.56em .7em}td:first-child,th:first-child{text-align:left}th{background:#e5eeea}header strong{color:#00776b}a{color:#045f62}</style><main><header><h1>Training INERTIA to preserve action events</h1><p>Can the exterior camera learn to ignore an accidental pixel shift while retaining changes that predict a robot command? We updated the final visual transformer block and both INERTIA output heads, then tested clean and perturbed recordings of the same held-out episodes.</p></header>'''
    html_doc+=f'<ul><li>On the ten withheld instructions the same-time penalty changed one-pixel sensitivity by <strong>{delta("withheld","clean","optical","selective","augment")}</strong> versus equally augmented downstream training. Values are paired mean differences and 95% instruction-bootstrap intervals.</li><li>On those same instructions the switch-F1 difference was <strong>{delta("withheld","clean","F1","selective","augment")}</strong>, and the continuous-arm MAE difference was <strong>{delta("withheld","clean","mae","selective","augment")}</strong>. Higher F1 and lower MAE are favorable.</li></ul>'
    html_doc+=f'<figure><img src="optical-example.jpg" alt="Three recorded or pixel-shifted exterior robot camera frames followed by the one-pixel absolute difference"><figcaption>{html.escape(cap)}</figcaption></figure>'
    html_doc+='''<h2>What was trained</h2><p>Eleven original DINO-backed v1c blocks process exterior RGB. The full trainable twelfth block, final normalization, global head and 16 spatial outputs produce 2,304 coordinates for each image. A causal motor reads these coordinates, the known instruction and the measured arm and finger state. It estimates six continuous arm controls, gripper command sign and a signed change in that command. Neither the previous demonstrator command nor a future image enters this network. Command changes can precede contact.</p><p>The four trainable objectives share source minibatches, optimizer budgets, initial motor, and original camera weights within each seed. The uniform penalty suppresses movement between every adjacent pair of measured physical frames. The same-time penalty suppresses changes between optical views of an identical physical frame. Augmented downstream-only training isolates the effect of supplying the paired images without penalizing representation distance. The clean downstream comparison repeats its input image. The fixed camera receives the same augmented images for motor training.</p><p>Each window contains four preceding visual observations and 24 supervised commands. Training used 540 windows from 180 demonstrations across 30 source instructions. Source validation used 108 windows from 54 demonstrations; familiar testing used 180 windows from 60 other demonstrations and excluded-instruction testing used 180 windows from 60 demonstrations. There are 73 switch occurrences across familiar test windows, corresponding to 65 unique switch instants, and 72 distinct switches on the ten excluded instructions. Source validation sets detection thresholds. All primary results use 450 matched continuation updates per seed. Each motor first received 600 frozen-camera updates. No new policy rollout was run here. A separate transfer assay below uses previously recorded physical command branches.</p>'''
    if (h/'trajectory_display.json').exists():
        orbit=(Path(__file__).parent/'trajectory_panel.html').read_text().replace('TRAJECTORY_DATA',json.dumps(read(h/'trajectory_display.json'),separators=(',',':'))).replace('TRAJECTORY_NAMES',json.dumps(NAMES))
        html_doc+=orbit
    event_caption=event_figure(h)
    if event_caption:html_doc+='<figure><img src="heldout-command.svg" alt="Three real physical frames and clean and jittered detection probabilities for four cameras"><figcaption>'+event_caption+'</figcaption></figure>'
    if 'signal_optical' in modes:html_doc+='<p>Two prospectively added source-controlled arms also preserve the original camera’s physical trajectory. The teacher averages clean and pixel-shifted increments from the same measured movement at spans of one and four controls. The student learns to reproduce these increments. The combined arm adds this constraint at the identical optical-penalty coefficient as the optical-only model. The frozen teacher is needed only during training. These arms were registered after two source-validation summaries were available, before their held-out comparison.</p>'
    if (h/'physical/complete.json').exists():sections+=physical_section(h,modes,NAMES)
    if (h/'use/complete.json').exists():sections+=use_section(h,modes,NAMES)
    html_doc+=sections+'<h2>Audit and interpretation</h2><p>MAE is in source action-standard-deviation units. F1 matches a causal alert to one expert gripper command switch of the same sign within two controls. Tasks without a ground-truth switch are excluded from F1; continuous-action scores include every task. Exact event AP ranks the two signed possibilities at their actual command frame; near-time AP permits ±2. The independent visual ridge sees only the current image coordinates and their most recent increment. It is freshly fitted on source images for every frozen final camera. Optical and physical distances weight the global and spatial coordinate groups equally. Rank uses four equally spaced measured states per window. CKA compares centered state or velocity Grams with the original frozen camera at the identical frames. Seed outcomes are averaged within each task before bootstrap.</p>'+controls+f'<p>The minimum cosine of recomputed clean versus archived original features across all {len(facts["plan"]):,} windows was {cos:.6f}. Gradient audit values above measure the un-clipped norm on the final transformer block at the initial optimization step.</p>'+selected+'<p>Source-validation-best checkpoints, per-source calibration gradients, per-window scores and exact per-instruction intervals are archived alongside this page. The comparison reuses LIBERO recordings previously available to this project. Completion, contact timing, camera motion in the real world and a new data distribution remain separate tests.</p><p><a href="paired_intervals.json">Exact task-paired comparisons</a> · <a href="verification.json">Model, split and event-count audit</a> · <a href="code/PROTOCOL.md">Registered design</a> · <a href="archive_receipt.json">Archive verification</a></p></main></html>'
    if (h/'native_training/index.html').is_file():
        html_doc=html_doc.replace('</header>','<p><a href="native_training/index.html">Follow-up study · train the visual block directly on measured robot interventions</a></p></header>',1)
    (h/'index.html').write_text(html_doc)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);generate(p.parse_args().root)
