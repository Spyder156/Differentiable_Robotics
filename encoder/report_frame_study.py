"""Aggregate the measured frame-policy study from archived per-episode results."""
import argparse
import base64
from collections import defaultdict
from datetime import datetime, timezone
from html import escape
import json
from pathlib import Path

import numpy as np

FRAME=['raw_frame','smooth_frame','inertia_frame','direction_frame']
TIMING=['inertia_fixed','inertia_credit','inertia_detach','inertia_shuffle']
ADAPT=[f'{s}_{a}' for s in ['raw','inertia'] for a in ['continued','adapted']]
JOINT=[f'inertia_{m}_{a}' for m in ['fixed','credit','detach'] for a in ['continued','adapted']]
MODELS=FRAME+TIMING+ADAPT+JOINT
ONLINE=FRAME+TIMING+ADAPT+[f'inertia_{m}_adapted' for m in ['fixed','credit','detach']]+['inertia_midpoint','inertia_forced_shuffle']
SEEDS=(11,22,33)
LABELS={'raw':'Frozen DINO','smooth':'Smoothed DINO','inertia':'INERTIA','direction':'Hand direction',
        'frame':'per frame','fixed':'fixed midpoint','credit':'boundary gradient','detach':'blocked gradient',
        'continued':'frozen continuation','adapted':'pixel adaptation','shuffle':'shuffled training',
        'midpoint':'force midpoint','forced':'force'}


def label(method):
    if method=='inertia_forced_shuffle':return 'INERTIA · force independent timing'
    return ' · '.join(LABELS.get(x,x) for x in method.split('_'))


def read(path):
    return json.loads(path.read_text()) if path.exists() else None


def table(headers,rows):
    def cells(data,tag):
        return '<tr>'+''.join(f'<{tag}>{escape(str(x))}</{tag}>' for x in data)+'</tr>'
    return '<div class="overflow"><table><thead>'+cells(headers,'th')+'</thead><tbody>'+''.join(cells(r,'td') for r in rows)+'</tbody></table></div>'


def avg(rows,key):
    return np.average([r[key] for r in rows],axis=0,weights=[r['frames'] for r in rows])


def paired(a,b):
    """Seed-averaged paired task effect. Task bootstrap conditions on the trained seeds."""
    effects=defaultdict(list)
    for seed in SEEDS:
        if seed not in a or seed not in b:continue
        left=a[seed]['unseen'];right=b[seed]['unseen']
        assert [(r['ep'],r['frames']) for r in left]==[(r['ep'],r['frames']) for r in right]
        for t in sorted({r['task'] for r in left}):
            effects[t].append(avg([r for r in left if r['task']==t],'normalized')-
                              avg([r for r in right if r['task']==t],'normalized'))
    return interval([np.mean(v) for v in effects.values()])


def interval(values):
    if not len(values):return 'pending'
    draws=np.random.default_rng(416).choice(values,(10000,len(values))).mean(1)
    lo,hi=np.quantile(draws,[.025,.975])
    return f'{np.mean(values):+.4f} [{lo:+.4f}, {hi:+.4f}]'


def report(root):
    models={m:{s:r for s in SEEDS if (r:=read(root/'models'/f'{m}_{s}.json')) is not None} for m in MODELS}
    live={m:{s:r for s in SEEDS if (r:=read(root/'online'/f'{m}_{s}.json')) is not None} for m in ONLINE}
    nroll=sum(len(r) for seeds in live.values() for r in seeds.values())
    def offline(methods):
        rows=[]
        for m in methods:
            results=models[m];record=[label(m),len(results)]
            if results:
                for split in ['validation','unseen']:
                    record.append(f"{np.mean([avg(v[split],'normalized') for v in results.values()]):.4f}")
                mae=np.mean([avg(v['unseen'],'mae') for v in results.values()],axis=0)
                record.extend([f'{mae[:3].mean():.3f}',f'{mae[3:6].mean():.3f}',f"{100*np.mean([avg(v['unseen'],'grip') for v in results.values()]):.1f}%"])
            else:record+=['—']*5
            rows.append(record)
        return table(['Policy','Seeds','Familiar L1 ↓','Unseen L1 ↓','Translation MAE ↓','Rotation MAE ↓','Gripper sign ↑'],rows)
    online=[]
    for m in ONLINE:
        flat=[r for rows in live[m].values() for r in rows]
        def score(group):
            return f"{sum(r['success'] for r in group)}/{len(group)}" if group else '—'
        online.append([label(m),sum(len(v)==16 for v in live[m].values()),
                       score([r for r in flat if r['suite']!='10']),score([r for r in flat if r['suite']=='10']),
                       f"{100*sum(r['calls'] for r in flat)/sum(r['steps'] for r in flat):.2f}" if flat and any(r['calls'] for r in flat) else '—'])
    compare=[]
    for a,b in [('inertia_frame','raw_frame'),('smooth_frame','raw_frame'),('direction_frame','inertia_frame'),
                ('raw_adapted','raw_continued'),('inertia_adapted','inertia_continued'),('inertia_credit','inertia_detach'),
                ('inertia_credit_adapted','inertia_detach_adapted')]:
        compare.append([label(a),label(b),paired(models[a],models[b])])
    interventions=[]
    for name in ['midpoint','shuffled']:
        effects=defaultdict(list)
        for seed in SEEDS:
            result=read(root/'models'/f'inertia_intervene_{seed}.json')
            if result:
                for t in sorted({r['task'] for r in result['unseen']}):
                    subset=[r for r in result['unseen'] if r['task']==t]
                    effects[t].append(avg(subset,'learned')-avg(subset,name))
        interventions.append(['Learned timing',name,interval([np.mean(v) for v in effects.values()])])
    joint_online=[]
    joint_trials=0
    for arm,comparison in [('midpoint','midpoint'),('shuffle','shuffled')]:
        measures=defaultdict(list)
        all_rows=[]
        for seed in SEEDS:
            r=read(root/'models'/f'joint_intervene_{seed}.json')
            if r:
                for t in sorted({e['task'] for e in r['unseen']}):
                    task_rows=[e for e in r['unseen'] if e['task']==t]
                    measures[t].append(avg(task_rows,'learned')-avg(task_rows,comparison))
            all_rows+=read(root/'joint_interventions'/f'{arm}_{seed}.json') or []
        interventions.append(['Jointly trained learned timing',comparison,interval([np.mean(v) for v in measures.values()])])
        joint_trials+=len(all_rows)
        counts=[]
        for familiar in (True,False):
            part=[r for r in all_rows if (r['suite']!='10')==familiar]
            counts.append(f"{sum(r['success'] for r in part)}/{len(part)}" if part else '—')
        joint_online.append(['Jointly trained · force '+arm,*counts])
    grasp=[]
    for m in FRAME[:3]+ADAPT+[f'inertia_{k}_adapted' for k in ['fixed','credit','detach']]:
        values=[v for s in SEEDS if (v:=read(root/'online'/f'{m}_{s}.grasp.json'))]
        if values:
            measures=[np.mean([v['scores']['all'][k] for v in values]) for k in ['accuracy','paired_ranking']]
            grasp.append([label(m),len(values),values[0]['n'],*(f'{v*100:.1f}%' for v in measures)])
    geometry=read(root/'geometry.json') or {}
    geo=[]
    for m in ['raw_frame','smooth_frame','inertia_frame','raw_adapted','inertia_adapted']+[f'inertia_{k}_adapted' for k in ['fixed','credit','detach']]:
        measurements=[geometry[f'{m}_{s}'] for s in SEEDS if f'{m}_{s}' in geometry]
        if measurements:
            geo.append([label(m),len(measurements),f"{np.mean([v['median_turn'] for v in measurements]):.1f}°",
                        f"{np.mean([v['pc3'] for v in measurements])*100:.1f}%",
                        f"{np.mean([v['n90'] for v in measurements]):.1f}"])
    online_effects=[]
    for a,b in [('inertia_frame','raw_frame'),('inertia_frame','smooth_frame'),('inertia_credit','inertia_fixed'),
                ('inertia_credit','inertia_midpoint'),('inertia_credit','inertia_forced_shuffle'),
                ('inertia_adapted','inertia_continued'),('raw_adapted','raw_continued')]:
        for familiar in (True,False):
            task_diffs=defaultdict(list)
            n=0
            for seed in SEEDS:
                if len(live[a].get(seed,[]))!=16 or len(live[b].get(seed,[]))!=16:continue
                left={(r['suite'],r['task'],r['init']):int(r['success']) for r in live[a][seed]}
                right={(r['suite'],r['task'],r['init']):int(r['success']) for r in live[b][seed]}
                assert left.keys()==right.keys()
                for key in left:
                    if (key[0]!='10')==familiar:
                        n+=1;task_diffs[key[:2]].append(left[key]-right[key])
            if n:
                online_effects.append([label(a),label(b),'Familiar' if familiar else 'Held out',n,
                                       interval([np.mean(v) for v in task_diffs.values()])])
    persistence=read(root/'command_persistence.json')
    persistence_text=''
    if persistence:
        err=persistence['unseen']['previous_command_teacher_forced']
        persistence_text=f'<p><b>Command persistence.</b> On the same unseen demonstrations, copying the previous demonstrator command gives normalized L1 {err:.4f}. The first frame uses the mean training command. This diagnostic has access to the demonstrator’s history. It explains how strong imitation scores can arise from temporal continuity alone. Rollout success and grasp-state readouts address different questions.</p>'
    pics=[]
    for name,title in [('dense-spatial-features','Pre-pooling patch features'),('spatial-feature-images','Pooled spatial features'),('adapted-spatial-features','INERTIA before and after action supervision')]:
        f=root.parent/'walkthrough/figures'/(name+'.png')
        if f.exists():pics.append(f'<details><summary>{title}</summary><img alt="{title}" src="data:image/png;base64,'+base64.b64encode(f.read_bytes()).decode()+'"></details>')
    scale_rows=[]
    scale_trials=0
    for m in FRAME[:3]:
        vals=[r for seed in SEEDS if (r:=read(root/'scale/models'/f'{m}_{seed}.json'))]
        starts=[r for seed in SEEDS for r in (read(root/'scale/online'/f'{m}_{seed}.json') or [])]
        scale_trials+=len(starts)
        cells=[label(m),len(vals)]
        for split in ['validation','unseen']:
            cells.append(f"{np.mean([avg(v[split],'normalized') for v in vals]):.4f}" if vals else '—')
        for familiar in (True,False):
            part=[r for r in starts if (r['suite']!='10')==familiar]
            cells.append(f"{sum(r['success'] for r in part)}/{len(part)}" if part else '—')
        scale_rows.append(cells)
    scaled={m:{seed:r for seed in SEEDS if (r:=read(root/'scale/models'/f'{m}_{seed}.json'))} for m in FRAME[:3]}
    for a,b in [('inertia_frame','raw_frame'),('smooth_frame','raw_frame')]:
        compare.append([label(a)+' (full split)',label(b)+' (full split)',paired(scaled[a],scaled[b])])
    ref=[]
    for file,suite in [('reference_familiar','Familiar'),('reference_unseen','Held-out LIBERO-10')]:
        obj=read(root/(file+'.json'))
        if obj:
            rs=[r for r in obj['results'] if suite!='Familiar' or r['task']==0]
            ref.append([suite,f"{sum(round(r['n']*r['success']) for r in rs)}/{sum(r['n'] for r in rs)}"])
    digest=''
    if nroll==816 and scale_trials==144 and joint_trials==96:
        def unseen_error(group,method):
            return np.mean([avg(v['unseen'],'normalized') for v in group[method].values()])
        visual=', '.join(f'{name} {unseen_error(scaled,m):.4f}' for m,name in zip(FRAME[:3],['raw DINO','smoothed DINO','INERTIA']))
        mixed={}
        for m in ('raw_frame','inertia_frame'):
            mixed[m]=np.mean([read(root/'online'/f'{m}_{s}.grasp.json')['scores']['all']['accuracy'] for s in SEEDS])
        rollout_rows=[r for directory in (root/'online',root/'scale/online',root/'joint_interventions')
                      for f in directory.glob('*.json') if not f.name.endswith('.grasp.json') for r in read(f)]
        unseen=[r for r in rollout_rows if r['suite']=='10']
        digest=(f'<h2>Findings</h2><ul><li><b>Geometry.</b> INERTIA required {geometry["inertia_frame_11"]["n90"]} components for 90% of sampled variance, against {geometry["raw_frame_11"]["n90"]} for raw DINO. Its contextual held-state readout scored {mixed["inertia_frame"]:.1%}, against {mixed["raw_frame"]:.1%} for raw DINO.</li>'
                f'<li><b>Control.</b> With 1,183 demonstrations, mean unseen action errors were {visual}. The experimental policies solved {sum(r["success"] for r in unseen)}/{len(unseen)} held-out rollout attempts across ten distinct unseen initial scenes.</li>'
                '<li><b>Boundaries.</b> After pixel adaptation, using learned turns gave a small imitation gain over a forced midpoint. Shuffling the same durations within each demonstration retained that gain. These trials provide no evidence that alignment with the measured turn improves closed-loop success.</li></ul>'
                '<p><b>Next milestone.</b> Retain the temporal gain while recovering a transferable held-object signal. Repeat the per-frame comparison against raw DINO and check recovery after a missed grasp before expanding the timing study.</p>')
    now=datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')
    coverage_note='' if digest else ' Rows with partial coverage are provisional.'
    parts=['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Frame representation study</title>',
    '<style>body{margin:auto;max-width:1040px;padding:28px 20px 60px;color:#18392e;background:#f8f8f2;font:16px/1.55 system-ui}h1,h2{font-family:Georgia,serif;line-height:1.1}h1{font-size:2.6rem}h2{margin-top:2em}p{max-width:82ch}.overflow{overflow:auto}table{width:100%;border-collapse:collapse;font-size:14px;background:#fff}td,th{text-align:left;padding:8px 10px;border-bottom:1px solid #d4dfd8}th{background:#e3ece4}img{width:100%;max-width:780px}summary{cursor:pointer;font-weight:bold}details{margin:1em 0}</style><main>',
    '<h1>Does a motion representation improve action prediction?</h1>',
    f'<p>Measured on the prepared LIBERO RunPod. Snapshot at {now}. Completed {sum(len(s) for s in models.values())}/{len(MODELS)*3} offline model evaluations and {nroll}/{len(ONLINE)*3*16} main-study simulator starts, plus {scale_trials}/144 scale-control starts and {joint_trials}/96 same-weight joint-policy intervention starts.{coverage_note}</p>',
    digest,'<h2>Per-frame prediction</h2><p>Every visual policy sees the external camera and instruction. A two-layer causal transformer mixes up to 32 observations and predicts seven commands per step. The direction diagnostic substitutes recent measured hand-translation directions for the image. It has privileged simulator information. Smoothed DINO uses an exponential moving average with weight 0.25 on the newest observation. INERTIA v1c uses its native single-frame features.</p>',offline(FRAME),persistence_text,
    '<p>Seeds 11, 22 and 33 use identical 240 training demonstrations and 60-episode familiar and unseen evaluation cohorts. The training loss is normalized command L1. Translation and rotation MAEs are in simulator command units. Gripper accuracy measures command sign. Offline evaluation averages per frame within each seed. DINO and INERTIA require different-sized input projections. INERTIA pretraining saw familiar-suite videos. LIBERO-10 was held out.</p>',
    '<h2 id="featuremaps">What the camera features contain</h2>',*pics,
    '<p>Ridge probes use one observation and the true instruction, holding whole tasks out of the probe fit. A held object and the same object returned to the table are rendered at identical hand and finger poses. Paired ranking compares the two renders per pose. Accuracy measures whether a common readout distinguishes their states across held-out tasks.</p>',
    table(['Mixed representation','Seeds','Poses per seed','Balanced accuracy','Paired ranking'],grasp),
    '<h2>Geometry after action supervision</h2><p>Each encoder is measured on the same 480 observations, eight equally spaced interior frames per held-out episode. Turning angles use adjacent observations in the full feature space. The PC columns use the centered pooled feature vector including CLS. These estimates apply to this cohort. The frozen baselines share one encoder across policy seeds.</p>',
    table(['Encoder','Checkpoints','Median local turn','Variance in PC1–3','PCs for 90% variance'],geo),
    '<h2>Action-supervised encoder adaptation</h2><p>Continue each trained frame policy for 150 updates on the same two 32-frame windows per update. The adaptation arm also updates the last DINO attention block’s query and value matrices. The continuation control updates only the policy. Both use the same window sequence and dropout seeds. This is parameter-limited pixel-to-action training.</p>',offline(ADAPT),
    '<h2>Motion-based tokenization</h2><p>The task-conditioned mixer precedes the turning rule. Each full 32-step block gets two plans. At the second decision a movement token summarizes the first interval’s mean state, displacement and duration. Attention combines it with the current anchor. The controller uses each live frame and the remaining displacement to the predicted destination. During training, action cost can change the distribution over causal stopping frames. The detached arm blocks that path. The shuffled arm permutes the trained credit policy’s cut lengths across matched training windows.</p>',offline(TIMING+JOINT),
    '<p>The shuffled offline diagnostic uses complete 32-step blocks. Other main-policy tables include the terminal partial block. The same-weight intervention below uses exactly the same complete blocks in both conditions.</p>',
    '<h2>Paired differences on unseen tasks</h2><p>Negative favors the first arm. The 95% interval bootstraps held-out tasks after averaging the paired differences over available seeds. It conditions on those training seeds.</p>',
    table(['First arm','Comparison','Task-mean normalized L1 difference [95% interval]'],compare+interventions),
    '<h2>Closed-loop task success</h2><p>Each seed gets two initial states on familiar task 0 in each of Spatial, Object and Goal, and on LIBERO-10 tasks 0, 2, 4, 6 and 8. Each entry counts successful starts over attempted starts. Repeated seeds use the same starts. Per-frame policies predict every step. In the timing study all full blocks have the same call budget. Episode termination can change realized calls per 100 steps. Online independent timing samples training-set durations.</p>',
    table(['Policy','Complete seeds / 3','Familiar successes','Unseen successes','Planner calls / 100 steps'],online),
    '<details><summary>Paired success differences by task</summary><p>Positive favors the first arm. Only seeds with complete, identical cohorts enter the calculation. Intervals resample tasks and condition on the trained seeds and fixed starts. The familiar and unseen cohorts contain only three and five tasks respectively.</p>',
    table(['First arm','Comparison','Suite','Paired trials','Success difference [95% interval]'],online_effects),'</details>',
    '<h2>Switch interventions after pixel adaptation</h2><p>Use the same jointly trained INERTIA boundary-credit weights with either a forced midpoint or an independent stopping time sampled from the familiar validation cohort. Compare with the joint boundary-gradient policy in the preceding table. The offline shuffled intervention permutes the exact realized durations within each episode.</p>',
    table(['Joint policy','Familiar successes','Unseen successes'],joint_online),
    '<h2>Training-budget control</h2><p>Same unchunked policies and evaluation cohorts, trained on the entire 1,183-demonstration familiar training split for 4,500 updates per seed. Both training data and updates increase, so this measures their combined effect. The scale-control rows are tracked separately from the main study.</p>',
    table(['Policy','Offline seeds','Familiar L1','Unseen L1','Familiar successes','Unseen successes'],scale_rows),
    '<h2>Reference controller</h2><p>The existing language-conditioned fixed-ten controller has a different architecture and training history. The reference gives context for the difficulty of the same starts.</p>',table(['Matched starts','Successes'],ref),
    '</main></html>']
    dest=root/'frame-study.html';tmp=dest.with_suffix('.tmp');tmp.write_text('\n'.join(parts));tmp.replace(dest)
    print(f'{now}: {nroll}/{len(ONLINE)*3*16} simulator starts',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);report(p.parse_args().root)
