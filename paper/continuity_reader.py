"""Publish synchronized matched native robot films and an auditable multi-study overview."""
import base64
import csv
import io
import json
import os
import shutil
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

H=Path('/media/raghav/HardDrive1/ActionTokenisation')
OUT=H/'continuity_study'
RUN=H/'continuity_foundation'
MED=H/'continuity_medium'
NAMES=dict(fixed6='Fixed every 6 controls',geo='GeoAAC · plan geometry',raw_geometry='Full-space turn · current image',
    ema_geometry='Full-space turn · uniform smoothing',adaptive_geometry='Full-space turn · adaptive smoothing',
    adaptive_direct='Direct · validation-selected',trained_direct='Direct · trained control',
    utility_geometry='Full-space turn · duration-aware',utility_direct='Direct · duration-aware')


ORD_NAMES=dict(blind_clock='Blind fair coin',source_calibrated='Same mixer · ordinary-source threshold',
    ordinary_geometry='Geometric clock trained on ordinary futures',ordinary_direct='Direct gate trained on ordinary futures')

def jpg(a,quality=80):
    b=io.BytesIO();Image.fromarray(a).save(b,format='JPEG',quality=quality)
    return base64.b64encode(b.getvalue()).decode()


def encode(file,alias=None):
    films=OUT/'films';films.mkdir(exist_ok=True)
    key=alias or file.stem;dest=films/(key+'.js')
    version='3'
    cache_key=file.stat().st_mtime_ns + int(version)
    if dest.exists() and dest.stat().st_mtime_ns==cache_key:return
    with np.load(file) as z:
        trace=dict(n=int(z['steps']),success=bool(z['success']),clauses=json.loads(str(z['clauses'])),
            history=z['history'].astype(int).tolist(),rgb=[jpg(im) for im in z['rgb']],wrist=[jpg(im) for im in z['wrist']])
        for k in ['decision_time','choices','cuts','frames']:trace[k]=z[k].tolist()
        trace['plans']=z['plans'].round(4).tolist()
        trace['jaw']=(1000*np.abs(z['q'][:,6]-z['q'][:,7])).round(2).tolist()
        trace['score']=z['score'].round(5).tolist();trace['turn']=z['turn'].round(5).tolist()
    temp=dest.with_suffix('.part')
    temp.write_text('window.recvTrace('+json.dumps(key)+','+json.dumps(trace,separators=(',',':'))+');');temp.replace(dest)
    os.utime(dest,ns=(file.stat().st_atime_ns,cache_key))


def generate():
    OUT.mkdir(exist_ok=True);films=RUN/'live'
    for source in [films,MED/'live',MED/'ordinary/live']:
        for f in sorted(source.glob('*.npz')):encode(f)
    for file in (MED/'natural').glob('*.npz'):
        k='_'.join(file.stem.split('_')[:3]);suffix=file.stem[len(k)+1:]
        encode(file,k+'_clean_'+suffix)
    if not (RUN/'verified.json').exists():return
    with (RUN/'trials.csv').open() as f:rows=list(csv.DictReader(f))
    cases=[]
    for row in rows:
        if row['mode']=='fixed6':
            cases.append(dict(key=row['case'],instruction=row['instruction'],init=row['initialization'],condition=row['condition']))
    score=json.loads((RUN/'results.json').read_text())
    counts={k:[score['clean']['rows'][k]['success'],score['shift']['rows'][k]['success'],score['clean']['rows'][k]['total_calls'], (str(score['clean']['rows'][k]['early'])+' / '+str(score['clean']['rows'][k]['decisions'])) if k not in ('fixed6','geo') else '—'] for k in NAMES}
    pair=score['clean']['paired']['ema_geometry'];ci=pair['paired_delta']['ci95']
    paired=f"Adaptive versus uniform smoothing on long tasks had {pair['adaptive_only']} adaptive-only and {pair['comparator_only']} uniform-only solves. The paired 95% interval across ten instructions was [{ci[0]*100:+.1f}, {ci[1]*100:+.1f}] percentage points."
    wait=json.loads((H/'continuity_wait/results.json').read_text())['prospective']
    r=wait['counts']
    evidence=[
        dict(title='Before placement',body='Across 576 held-out ACT rollouts, the robot never newly satisfied a required object-placement predicate. Single-placement tasks also failed. The seven observed goal changes involved drawers or the stove.',url='../continuity_audit/index.html'),
        dict(title='Timing a gripper command on a new instruction',body='Camera-only command-event F1 was 0.533 on 150 held-out familiar demonstrations and 0.002 on 379 demonstrations of unseen instructions. Training with the slow state and immediate visual residual reduced unseen arm error from 0.774 to 0.739. Masking the residual after training barely changed arm error.',url='../continuity_events/index.html'),
        dict(title='When to retry the same grasp',body=f"On 96 new physical starts, the adaptive geometric reader placed {r['wait_adaptive_geometry_ensemble']['placed']} mugs, uniform smoothing placed {r['wait_ema_geometry_ensemble']['placed']}, current images placed {r['wait_raw_geometry_ensemble']['placed']}, retrying at +5 placed {r['fixed_5']['placed']}, and retrying at +8 placed {r['fixed_8']['placed']}. Every attempt received exactly one retry. All five branch outcomes were executed to completion from the same measured starting history. The shared recovery primitive has access to object poses.",url='../continuity_wait/confirm_trials.csv'),
        dict(title='Recognizing a perturbation and benefiting from a replan',body='A causal detector recognized 43/48 shifted or sham scenes. Replanning immediately when it fired solved 43/48, versus 45/48 for carrying the plan. Only four physical forks changed terminal success.',url='../continuity_audit/branch_return/index.html')]
    for title,body,url in [
        ('Smoothness during a physical rollout','Same motor and same start under unfiltered, smoothed and delayed camera inputs. The immediate and delayed restoration arms isolate contact timing.','../continuity_control/index.html'),
        ('Physical hand motion','Compare actual arm speed and third finite differences under camera smoothing. The position traces share physical starts and comparison windows.','../continuity_motion/results.json'),
        ('What did the fingers actually touch?','Native contact instrumentation distinguishes reaching, touching, grasping and lifting the requested object.','../continuity_acquisition/index.html'),
        ('Approach error prevents contact','On six fresh held-out tasks, a privileged correction to the target-relative wrist translation plus closure touched the intended object on six and grasped and lifted it on two. The parent touched two and lifted none. Neither completed a placement.','../continuity_approach/index.html'),
        ('Which part of a grasp is missing?','On six further held-out starts, a privileged ordered wrist-position and gripper reference lifted four targets. Adding wrist orientation lifted five, compared with zero under the parent and three under a rotated-orientation control. All five rescued grasps still held the object at handoff; the parent later lost all five. Zero placements.','../continuity_pose/index.html'),
        ('Train the slow arm and fast gripper together','With six from-scratch fits and paired starts, the split motor solved 60/72, all-EMA 62/72 and all-current 64/72. True held lifts were 47/64, 50/64 and 51/64. The highest result depended on the fit.','../continuity_control/joint_fit/index.html'),
        ('Does a split-trained policy need fresh jaw vision?','With split-trained weights held identical, replacing fresh jaw features with smoothed ones gained one solve and lost none on both fits. The mean improvement previously attributed to a fast gripper did not survive this same-checkpoint test.','../continuity_control/joint_channels/index.html'),
        ('Arm and fingers respond differently','Across 36 matched starts the first changed motor command was in the arm on every start. The raw and smoothed jaw commands began to produce different physical apertures much later.','../continuity_control/channels/index.html'),
        ('Trainable ACT visual filter','A learned patch-level gain competes with raw and uniform filters using the same motor and new starts.','../continuity_control/adaptive/index.html'),
        ('Relearn the gripper','The two gripper readouts share the same six control steps of multimodal history. Source demonstration scores and physical actuation are measured separately.','../continuity_grip/index.html'),
        ('Train on executed physical motion','Across 40 independent native starts, supervising INERTIA with executed action branches lowered image-only hand displacement error from 7.756 to 6.887 mm and raised primitive identification from 57.1% to 62.0%. The command-average control reached 6.896 mm and 63.6%.','../continuity_camera/native_training/index.html'),
        ('Move the object 5.5 cm','On 18 signed target relocations, a single annotated reference plus live visual correction lifted 17 objects and placed 14, versus six lifts and three placements with zero-shift feedback. On eight held-out long layouts, placements rose from three to six and full goals stayed two.','../continuity_shift/index.html'),
        ('One successful reference demonstration','An annotated goal-object crop in a prior successful demonstration supplies a grasp and lift reference. The fresh rollout uses camera observations and robot feedback. Compare visual relocation, zero shift, action replay and ACT.','../continuity_reference/index.html'),
        ('Train the camera itself','Matched visual-tail fits compare penalties on successive physical frames with consistency across two views of the very same physical instant.','../continuity_camera/index.html')]:
        if (OUT/url).exists():evidence.append(dict(title=title,body=body,url=url))
    methods=NAMES.copy()
    medium={}; ordinary={}
    if (MED/'verified.json').exists():
        methods['oriented_geometry']='Goal-conditioned signed turn'
        methods['oriented_unsigned_control']='Same fitted mixer · unsigned turn'
        medium=json.loads((MED/'results.json').read_text())
        with (MED/'trials.csv').open() as f:medium_rows=list(csv.DictReader(f))
        for method,v in medium.items():
            sub=[r for r in medium_rows if r['mode']==method]
            v['early']=sum(int(r['early']) for r in sub)
            v['decisions']=sum(int(r['decisions']) for r in sub)
        with (MED/'trials.csv').open() as f:
            for row in csv.DictReader(f):
                if row['mode']=='fixed6':
                    cases.append(dict(key=row['case'],instruction=row['instruction'],init=row['init'],condition='clean',medium=True))
    if (MED/'ordinary/remote_evidence.json').is_file() and (MED/'ordinary/results.json').is_file():
        ordinary=json.loads((MED/'ordinary/results.json').read_text());methods.update(ORD_NAMES)
        spec=json.loads((MED/'ordinary/protocol.json').read_text())
        for c in spec['evaluation']:
            key=f"{c['suite']}_t{c['task']:02}_i{c['init']:02}"
            with np.load(MED/'ordinary/live'/(key+'_clean_fixed6.npz')) as z:
                cases.append(dict(key=key,instruction=str(z['instruction']),init=c['init'],condition='clean',ordinary=True))
    thresholds=json.loads((RUN/'fit_lock.json').read_text())['threshold']
    thresholds.update(json.loads((RUN/'utility_fit.json').read_text())['threshold'])
    if (MED/'oriented_fit.json').exists():
        thresholds['oriented_geometry']=json.loads((MED/'oriented_fit.json').read_text())['threshold']
    if (MED/'direction_fit.json').exists():thresholds['oriented_unsigned_control']=json.loads((MED/'direction_fit.json').read_text())['threshold']
    if (MED/'ordinary/fit_lock.json').exists():
        thresholds.update(json.loads((MED/'ordinary/fit_lock.json').read_text())['threshold'])
        thresholds['blind_clock']=.5
    natural=json.loads((MED/'natural_results.json').read_text()) if (MED/'natural_verified.json').exists() else {}
    if natural:methods.update(release10='π0.5 · execute full plan',natural_geo='GeoAAC · unrestricted')
    (OUT/'catalog.js').write_text('window.CATALOG='+json.dumps(dict(ordinary=ordinary,thresholds=thresholds,natural=natural,names=methods,cases=cases,results=counts,medium=medium,paired=paired,evidence=evidence),separators=(',',':'))+';')
    shutil.copyfile(Path(__file__).with_name('continuity_viewer.html'),OUT/'index.html')
    print('Published',len(list((OUT/'films').glob('*.js'))),'recordings across',len(cases),'matched starts')


def rerun():
    import rerun as rr
    import rerun.blueprint as bp
    with (RUN/'trials.csv').open() as f:rows=list(csv.DictReader(f))
    cases=sorted({r['case'] for r in rows if r['condition']=='clean'})
    ordinary_key='10_t00_i36';medium_key=None
    def load(case,mode):
        if case==medium_key:
            with np.load(MED/'live'/(case+'_clean_'+mode+'.npz')) as z:return {k:z[k] for k in z.files}
        if case==ordinary_key:
            with np.load(MED/'ordinary/live'/(case+'_clean_'+mode+'.npz')) as z:return {k:z[k] for k in z.files}
        entry=next(r for r in rows if r['case']==case and r['mode']==mode)
        with np.load(RUN/'live'/entry['archive']) as z:return {k:z[k] for k in z.files}
    # First registered case, then both directions of disagreement if they exist.
    showcase=[('First registered start','10_t00_i12')];taken={'10_t00_i12'}
    for title,x,y in [('Adaptive-only solve','1','0'),('Fixed-only solve','0','1')]:
        for k in cases:
            vals={r['mode']:r['success'] for r in rows if r['case']==k}
            if k not in taken and vals['adaptive_geometry']==x and vals['fixed6']==y:
                showcase.append((title,k));taken.add(k);break
    selections={k:['adaptive_geometry','fixed6','geo'] for _,k in showcase}
    if (MED/'verified.json').is_file():
        with (MED/'trials.csv').open() as file:medium=list(csv.DictReader(file))
        groups={}
        for trial in medium:groups.setdefault(trial['case'],{})[trial['mode']]=int(trial['solved'])
        medium_key=next((k for k,v in groups.items() if v['trained_direct']>v['adaptive_geometry']),None)
        if medium_key:
            showcase.append(('Direct gate wins on a harder task',medium_key))
            selections[medium_key]=['trained_direct','adaptive_geometry','fixed6']
    if (MED/'ordinary/remote_evidence.json').is_file():
        showcase.append(('Training at ordinary opportunities',ordinary_key))
        selections[ordinary_key]=['adaptive_geometry','ordinary_geometry','ordinary_direct']
    names=NAMES|ORD_NAMES;blue=[]
    for title,case in showcase:
        row=[]
        for m in selections[case]:
            p=case+'/'+m
            row.append(bp.Vertical(bp.Spatial2DView(origin=p+'/exterior',name=names[m]),bp.Spatial2DView(origin=p+'/wrist',name='Wrist camera'),
                bp.TextDocumentView(origin=p+'/decision',name='Active plan'),row_shares=[1,.7,.56],name=names[m]))
        blue.append(bp.Vertical(bp.Horizontal(*row),bp.TimeSeriesView(origin=case+'/issues',name='Plan issues per clock'),name=title,row_shares=[4,1]))
    import continuity_examples
    blue.extend(continuity_examples.blueprint(bp))
    layout=bp.Blueprint(bp.Tabs(*blue),bp.TimePanel(timeline='control',expanded=False,play_state='Paused',fps=12),bp.SelectionPanel(expanded=False),bp.BlueprintPanel(expanded=False),auto_views=False)
    rec=rr.RecordingStream('Continuity study · π0.5');temp=OUT/'building.rrd';rec.save(temp,default_blueprint=layout);rec.send_blueprint(layout)
    for _,case in showcase:
        for idx,mode in enumerate(selections[case]):
            z=load(case,mode);p=case+'/'+mode
            rec.log(case+'/issues/'+mode,rr.SeriesPoints(names=names[mode],marker_sizes=5),static=True)
            rec.send_columns(case+'/issues/'+mode,[rr.TimeColumn('control',sequence=z['cuts'])],rr.Scalars.columns(scalars=np.full(len(z['cuts']),3-idx)))
            if len(z['score']):
                for v in ['score','turn']:
                    rec.send_columns(p+'/'+v,[rr.TimeColumn('control',sequence=z['decision_time'])],rr.Scalars.columns(scalars=z[v]))
            for t,x,w in zip(z['frames'],z['rgb'],z['wrist']):
                rec.set_time('control',sequence=int(t))
                for key,img in [('exterior',x),('wrist',w)]:rec.log(p+'/'+key,rr.Image(img).compress(jpeg_quality=85))
            for t in range(int(z['steps'])+1):
                rec.set_time('control',sequence=t);j=int(np.searchsorted(z['cuts'],t,side='right')-1);cut=int(z['cuts'][j])
                k=int(np.searchsorted(z['decision_time'],t,side='right')-1)
                if t==int(z['steps']):message='Solved' if z['success'] else 'Time limit'
                else:
                    message=f'Chunk {j+1} · issued {cut} · executing row {t-cut}'
                    rec.log(p+'/motor_command',rr.Tensor(z['action'][t]))
                    rec.log(p+'/measured_robot',rr.Tensor(z['q'][t]))
                    if t==cut:rec.log(p+'/full_issued_plan',rr.Tensor(z['plans'][j]))
                camera=int(z['frames'][np.searchsorted(z['frames'],t,side='right')-1])
                state=' · '.join(('✓ ' if v else '○ ')+' '.join(cl) for v,cl in zip(z['history'][t],json.loads(str(z['clauses']))))
                info=f'**{message}**\n\nControl {t}. Camera recorded at {camera}. {state}'
                if k>=0:info+=f"\n\nLast clock decision at {z['decision_time'][k]} → phase {z['choices'][k]}."
                rec.log(p+'/decision',rr.TextDocument(info,media_type='text/markdown'))
    continuity_examples.record(rec,rr)
    rec.flush();rec.disconnect();temp.replace(OUT/'continuity.rrd')


if __name__=='__main__':
    import sys
    generate()
    if '--rerun' in sys.argv:rerun()
