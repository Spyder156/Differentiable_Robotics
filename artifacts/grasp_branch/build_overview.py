"""Build a local interactive research report from actual policy decisions and images."""
import argparse
import base64
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image


def read(path):
    return json.loads(path.read_text())


def image(frame):
    f=io.BytesIO()
    Image.fromarray(frame).save(f,format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(f.getvalue()).decode()


def table(headers, lines):
    return '<table><thead><tr>'+''.join('<th>'+s+'</th>' for s in headers)+'</tr></thead><tbody>'+''.join(
        '<tr>'+''.join('<td>'+str(x)+'</td>' for x in line)+'</tr>' for line in lines)+'</tbody></table>'


def stopping_section(root):
    path=root/'stopping/results.json'
    if not path.exists():return ''
    j=read(path);gate=j['stats']['stopping']
    effects=j['stopping_minus_same_ids_at_fixed_time']
    lines=[[str(t),f"{100*mid:+.1f}",f"{100*lo:+.1f} to {100*hi:+.1f}"] for t,(mid,lo,hi) in effects.items()]
    text=(f"<h3>Training the decision to wait</h3><p>Backward induction uses the {j['training_native_branches']:,} training "
            f"forks to estimate the payoff from waiting for the next observation. A call price was calibrated on "
            f"validation. This policy placed {gate['successes']}/96 with {gate['calls']} calls on the previously used "
            "timing cohort. The comparisons below hold the chosen episodes fixed and change only the moment of reacquisition.</p>"
            +table(['Force retry at lift step','Learned timing gain (pp)','95% scene interval (pp)'],lines))
    text+='<p>Perfect trial selection at fixed step 8 already solves 72/96. Choosing the best trial and time raises that ceiling to 76/96. This instrument has four additional placements available from ideal variable timing.</p>'
    secondary=root/'stopping/learned_turn/native_results.json'
    if secondary.exists():
        methods=read(secondary)['policies']
        text+="<h3>Training the mixer on the value of waiting</h3><p>The learned geometric mixer and free readout use the same downstream target. "
        text+="Every model is evaluated against the same measured endpoints. Test data here are reused for this secondary comparison.</p>"
        text+=table(['Trained policy','Calls','Placements / 96'],[[k.replace('_',' '),r['calls'],r['successes']] for k,r in methods.items()])
    return text


def jitter_section(root):
    path=root/'identity/camera_jitter/scores.json'
    if not path.exists():return ''
    j=read(path);lines=[]
    for radius in (1,3):
        for key in ('raw_geometry_both','inertia_geometry_both','raw_value_both','inertia_value_both'):
            records=[r for r in j if (r['radius'],r['policy'])==(radius,key)]
            assert len(records)==2
            view=lambda k:' / '.join(str(r[k]) for r in records)
            lines.append([f'±{radius} px',key.replace('_both','').replace('raw','DINO').replace('inertia','INERTIA').replace('_',' '),view('placed'),view('calls'),view('flipped')])
    return ("<section><h2>How much camera motion changes a decision</h2><p>Both visual policies reached the ceiling on clean goal swaps. "
            "We shifted each decision frame independently by up to one or three pixels in each axis, with reflected borders. "
            "We held the weights, validation thresholds, robot state and camera-targeted recovery fixed. "
            "The two numbers per cell are two draws of jitter on the same 96 instructed trials. This secondary stress test isolates the decision camera.</p>"
            +table(['Jitter','Policy','Placed / 96','Calls','Decisions changed'],lines)+
            "<p>At three pixels the INERTIA turn rule spent 78–79 retries, up from 48. DINO spent 56–60. "
            "A policy can still place the mug after an unnecessary retry, so the call count reveals sensitivity that success alone conceals.</p></section>")


def view_section(root):
    archive=root/'identity/view_training'
    if not (archive/'results.json').exists():return ''
    outcomes=read(archive/'results.json');lines=[]
    for src in ('raw','inertia'):
        for name in ('base','clean','paired'):
            rows=[r for r in outcomes if r['source']==src and r['training']==name and r['noise_seed']]
            lines.append([('DINO' if src=='raw' else 'INERTIA'),{'base':'Original','clean':'Extra clean training','paired':'Paired-view training'}[name],
                          *[' / '.join(str(r[k]) for r in rows) for k in ('placed','calls','flips')]])
    text=("<section><h2>Learning a representation that keeps the same decision under camera jitter</h2>"
          "<p>We initialized from each geometric policy and trained a visual adapter before the mixer. A second view of the "
          "same history received an independent shift of up to three pixels per frame. Native branch outcomes train the turn, while "
          "the adapter learns to recover the clean visual state and its frame-to-frame change. The backbone weights stay frozen. "
          "The clean-only control uses the same adapter, optimization steps, and three seeds. Online thresholds are calibrated on clean validation.</p>"
          +table(['Backbone','Training','Placed / 96','Retry calls','Decision flips'],lines)+
          "<p>Each pair of numbers corresponds to two fresh jitter draws on the 96 original instructed trials. "
          "All six policies solve 96/96 with 48 calls on clean images. Extra clean training also stabilizes DINO in this test. "
          "For INERTIA the paired-view objective makes a substantial difference.</p>")
    if (archive/'fresh_results.json').exists():
        rows=read(archive/'fresh_results.json')
        text+="<h3>Transfer to a fresh layout cohort</h3><p>These 48 additional physical histories use independent layout jitter within the same held-out scene groups. "
        text+="Every decision is evaluated against the actual native paths of the learned motor controller. Five pixels is beyond the training jitter radius.</p>"
        text+=table(['Shift','Backbone','Training','Calls','Learned placements / 96','Flips vs clean'],[
            [f"±{r['radius']} px",r['source'].replace('raw','DINO').replace('inertia','INERTIA'),r['training'],r['calls'],r['placed']['learned'],r['flips']]
            for r in rows if r['radius']])
    return text+'</section>'


def motor_section(root):
    motor=root/'identity/motor';path=motor/'outcomes.json'
    if not path.exists():return ''
    data=read(path)['cohorts']['fresh'];lines=[]
    for name,r in data['results'].items():
        lines.append([name.replace('_',' '),r['calls'],r['successes']['learned'],r['successes']['scripted']])
    out=('<section><h2>Can a learned controller execute the decision?</h2><p>We trained a low-level controller on '
         'successful simulator demonstrations. It learns phase durations, target positions, feedback gains and gripper commands. '
         'At every physics control tick it receives measured arm and finger state, previous action, the elapsed time, '
         'a camera-estimated reacquisition target and a supplied plate position. The initial approach is scripted, and the demonstration family uses fixed wrist orientation. Both the affine feedback policy and a '
         'neural-residual variant placed 22/24 in validation. A prespecified tie rule selected the affine controller. '
         'The table uses 48 fresh physical histories with two instructions each, from the same held-out base scenes.</p>')
    directory=motor/'fresh/learned'
    uid=sorted(directory.glob('*.json'))[0].stem
    visuals=[]
    for a in ['continue','white','red']:
        with np.load(directory/(uid+'_'+a+'.npz')) as z:
            frames=[Image.fromarray(x) for x in z['rgb']]
        buffer=io.BytesIO()
        frames[0].save(buffer,format='WEBP',save_all=True,append_images=frames[1:],duration=230,loop=0,quality=88)
        src='data:image/webp;base64,'+base64.b64encode(buffer.getvalue()).decode()
        visuals.append('<div class="tile"><b>'+('Continue' if a=='continue' else 'Reacquire '+a)+'</b><p><img alt="Learned control sequence" src="'+src+'"></p></div>')
    out+=table(['Gate','Retry calls','Learned control / 96','Scripted control / 96'],lines)
    return out+'<figure><div class="tiles">'+''.join(visuals)+'</div><figcaption>Learned arm and gripper commands, first fresh scene '+uid+'. All three clips start from the identical physical state.</figcaption></figure></section>'


def build(root, template):
    identity=root/'identity'
    twin=read(identity/'results.json')
    lock=read(identity/'seal.json')
    studies=[read(root/p/'analysis/outcomes.json') for p in ['evaluation','vision-target/evaluation','fresh-vision/evaluation']]
    names={'random':'Random, seeded','aperture':'Measured finger opening','inertia_detached_both':'INERTIA turn, no outcome gradient',
           'none_geometry_proprio':'Robot state + command, learned turn','raw_geometry_both':'DINO, learned turn',
           'inertia_geometry_both':'INERTIA, learned turn','raw_value_both':'DINO, free value gate','inertia_value_both':'INERTIA, free value gate'}
    values=lambda d:{x['policy']:x['successful'] for x in d['results'] if x['budget']==.5 and x['mode']=='exact_budget'}
    native=table(['Decision at lift','Native target','Camera before release','Camera after release'],
                 [['Always continue · 0 retries',*[j['always_continue'] for j in studies]],
                  *[[v,*[values(j)[k] for j in studies]] for k,v in names.items()],
                  ['Always retry · 96 retries',*[j['always_replan'] for j in studies]],
                  ['Best of two outcomes per trial',*[j['oracle'] for j in studies]]])
    names2={'continue':'Always continue','random48':'Random, 48 calls','goal_red_only':'Retry only on “red”',
            'none_value_proprio':'Robot state + goal','raw_geometry_both':'Raw DINO turn','inertia_geometry_both':'INERTIA turn',
            'relation_detached_both':'Object-relative turn without outcome credit','relation_geometry_both':'Object-relative learned turn',
            'relation_value_both':'Object-relative free value gate','always_retry':'Always retry'}
    for k,v in twin['visual']['results'].items():
        if v['secondary']:names2[k]=k.replace('_',' ').replace('pixel to turn/','RGB to turn · ').replace('matched ranking/','Matched loss · ')
    lines=[]
    for k,name in names2.items():
        a,b=[twin[s]['results'][k] for s in ['native','visual']]
        lines.append([name,a['retries'],a['success'],b['success'],str(b['both_goals'])+' / 48'])
    identity_table=table(['Decision rule','Retry calls','Native target','Camera target','Both goals placed¹'],lines)
    trials={}
    for uid in sorted({r['id'].rsplit('_',1)[0] for r in lock['rows']}):
        with np.load(identity/'visual'/(uid+'.npz')) as z:
            frames=z['rgb']
        with np.load(identity/'prefixes'/(uid+'.npz')) as z:
            prefix=[image(z['rgb'][t]) for t in [0,11,21,31]]
        met=read(identity/'visual'/(uid+'.json'))
        trials[uid]=dict(prefix=prefix,terminal=[image(f) for f in frames[1:]],success=met['success'],choices={})
        for name in ('relation_geometry_both','inertia_geometry_both','none_value_proprio','relation_detached_both'):
            bits=lock['policies'][name]
            trials[uid]['choices'][name]=[bool(bits[next(j for j,r in enumerate(lock['rows']) if r['id']==uid+'_'+c)]) for c in ['white','red']]
    timing=read(root/'timing/analysis/outcomes.json')
    timing_rows=[[x['policy'].replace('_',' '),x['calls'],x['successes'],
                 ' / '.join(str(x['time_distribution'][str(t)]) for t in (1,3,5,8))]
                 for x in timing['results'] if x['mode']=='sequential']
    tr=table(['Causal first crossing','Calls','Placed / 96','Calls at steps 1 / 3 / 5 / 8'],timing_rows)
    links={'evaluation/report/prospective-report.html':'Single-mug native target',
           'vision-target/evaluation/report/prospective-report.html':'Pre-release camera',
           'fresh-vision/evaluation/report/prospective-report.html':'Post-release camera'}
    for p in sorted((root/'timing/report').glob('*.html')):links[str(p.relative_to(root))]='Four-opportunity native playback'
    sections=[f'<a href="{p}">{s} ↗</a>' for p,s in links.items() if (root/p).is_file()]
    body=template.read_text()
    slots=dict(STOPPING=stopping_section(root),JITTER=jitter_section(root)+view_section(root),MOTOR=motor_section(root),SINGLE=native,IDENTITY=identity_table,TIMING=tr,CLOCKCOUNT=str(timing['refresh_time_changes_outcome']),
               CLOCKCEILING=str(timing['best_unconstrained']),CLOCKCONT=str(timing['never']),
               CEILING=str(twin['visual']['upper_bound']),GALLERY=json.dumps(trials,separators=(',',':')),
               MANIFOLD=json.dumps(read(identity/'trajectory_display.json'),separators=(',',':')),LINKS=' &nbsp; '.join(sections))
    for k,v in slots.items():body=body.replace('@@'+k+'@@',v)
    if '@@' in body:raise ValueError('Unresolved data slot')
    (root/'index.html').write_text(body)
    return list(links)


def package(root, links):
    output=root/'grasp-study.zip'
    temporary=output.with_suffix('.partial')
    with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        z.write(root/'index.html','index.html')
        z.write(Path(__file__).with_name('FINDINGS.md'),'FINDINGS.md')
        for name in links:
            if (root/name).is_file():z.write(root/name,name)
    temporary.replace(output)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--bundle',action='store_true');a=p.parse_args()
    links=build(a.root,Path(__file__).with_name('overview.html'))
    if a.bundle:package(a.root,links)
