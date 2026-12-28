"""Assemble synchronized rollout, recovery and encoder views from native study archives."""
import argparse
import csv
import hashlib
import json
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont
import rerun as rr
import rerun.blueprint as bp

MODES = ('geometry', 'direct', 'fixed')
LABEL = dict(geometry='Geometric timing', direct='Direct replan gate', fixed='Fixed timing')
COL = dict(geometry='#56dbc2', direct='#edb46d', fixed='#86b1ff')
CHUNKS = ['#56dbc2', '#a499ed', '#f0bb75', '#72b2ed']
CASES = dict(bottle='goal_2_43_22_pulse', bowl='spatial_7_18_22_clean')
CONTROL = 'control'
MOTOR = ['x', 'y', 'z', 'rx', 'ry', 'rz', 'grip']
BASE = '#101821'
MUTED = '#b4c3cf'
WHITE = '#f3f5f6'


@lru_cache(None)
def font(px, bold=False):
    name = 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'
    return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/'+name, px)


def ink(draw, xy, text, size=15, color=WHITE, bold=False):
    draw.text(xy, text, font=font(size, bold), fill=color, anchor='lt')


def image(rec, path, rgb):
    rec.log(path, rr.Image(np.asarray(rgb)).compress(jpeg_quality=87))


def doc(rec, path, message, static=False):
    rec.log(path, rr.TextDocument(message, media_type='text/markdown'), static=static)


def series(rec, path, values, ticks=None, name=None, color=None, points=False):
    color = ImageColor.getrgb(color) if color else None
    style = rr.SeriesPoints(names=name, colors=color, marker_sizes=6) if points else rr.SeriesLines(names=name, colors=color)
    rec.log(path, style, static=True)
    ticks = np.arange(len(values)) if ticks is None else ticks
    rec.send_columns(path,indexes=[rr.TimeColumn(CONTROL,sequence=ticks)],columns=rr.Scalars.columns(scalars=values))


def at(rec, tick):
    rec.set_time(CONTROL, sequence=int(tick))


def spatial(path, title):
    return bp.Spatial2DView(origin=path, name=title)


def textview(path, title):
    return bp.TextDocumentView(origin=path, name=title)


def chart(path, title):
    return bp.TimeSeriesView(origin=path, name=title)


def decision(t, launch, mode):
    phase = t % 20
    if t == launch:
        if phase == 0: return 'ISSUE  /  block start'
        if mode == 'fixed': return 'ISSUE  /  fixed phase 10'
        if phase == 14: return 'ISSUE  /  deadline'
        return 'ISSUE  /  score met threshold'
    if phase < 6: return 'RUN  /  window opens at phase 6'
    if launch % 20: return 'RUN  /  second plan in progress'
    if mode == 'fixed': return 'RUN  /  waiting for phase 10'
    return 'RUN  /  score below threshold'


def load_trial(root, out, prefix, mode):
    run = root/'dec29_path_actor/transfer'
    name = f'{prefix}_full_{mode}.npz'
    src = run/'test'/name
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    assert digest == json.loads((run/'receipts'/src.with_suffix('.json').name).read_text())['sha256']
    with np.load(src) as a:
        data = {k:a[k] for k in a.files}
    data['archive'] = src
    data['digest'] = digest
    dense = out/'dense'/name
    data['dense'] = False
    if dense.exists():
        report = json.loads(dense.with_suffix('.json').read_text())
        assert report['archive_sha256']==digest and report['outcome'] and report['start']
        assert all(report[k][0]==report[k][1] for k in ('sensors','frames'))
        with np.load(dense) as a:
            data['wrist'] = a['wrist']
            rgb = a['rgb']
        assert np.array_equal(rgb[data['frames'],::2,::2], data['rgb'])
        data.update(rgb=rgb,frames=np.arange(len(rgb)),dense=True)
    return data


def progress_tile(canvas, mode, d, tick, x, last):
    draw = ImageDraw.Draw(canvas)
    t = min(tick, int(d['steps']))
    end = t == int(d['steps'])
    ix = np.searchsorted(d['frames'],t,side='right')-1
    camera_tick = d['frames'][ix]
    frame = Image.fromarray(d['rgb'][ix]).resize((272,272))
    canvas.paste(frame,(x,78))
    ink(draw,(x,49),LABEL[mode],20,COL[mode],True)
    j = np.searchsorted(d['calls'],t,side='right')-1
    start = int(d['calls'][j])
    reason = decision(t,start,mode) if not end else ('PLACED' if d['success'] else 'TIME LIMIT')
    accent = ('#77df95' if d['success'] else '#ff9d91') if end else CHUNKS[j%4]
    draw.rectangle((x,348,x+271,354),fill=accent)
    ink(draw,(x,365),reason,14,accent,True)
    ink(draw,(x,390),f'Chunk {j+1}   ·   issued {start}   ·   '+(f'end {t}' if end else f'age {t-start}'),15)
    ink(draw,(x,413),f'Camera tick {camera_tick}   ·   '+('terminal frame' if end else 'observation before command'),12,MUTED)
    span = 271/last
    for i,a in enumerate(d['calls']):
        b = d['calls'][i+1] if i+1<len(d['calls']) else int(d['steps'])
        draw.rectangle((x+int(a*span),442,x+max(int(a*span),int(b*span)-1),450),fill=CHUNKS[i%4])
    cursor = x+int(t*span)
    draw.line((cursor,436,cursor,455),fill='white',width=3)


def dashboard(rec, root, runs, out):
    last=max(int(d['steps']) for d in runs.values())
    movie=out/(root+'.mp4')
    proc=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
        '-s','872x486','-r','10','-i','-','-an','-c:v','libx264','-preset','veryfast','-crf','19',
        '-pix_fmt','yuv420p','-movflags','+faststart',str(movie)],stdin=subprocess.PIPE)
    try:
        for t in range(last+1):
            at(rec,t)
            im=Image.new('RGB',(872,486),BASE);draw=ImageDraw.Draw(im)
            ink(draw,(16,12),str(runs['geometry']['instruction']).capitalize(),19,WHITE,True)
            ink(draw,(778,16),f'tick {t:03}',15,MUTED)
            for i,(mode,d) in enumerate(runs.items()):
                progress_tile(im,mode,d,t,16+284*i,last)
            ink(draw,(16,466),'Colored intervals are issued chunks. White marks the current tick. Each policy drives its own robot from the same reset.',12,MUTED)
            image(rec,root+'/compare',im)
            proc.stdin.write(im.tobytes())
    finally:
        proc.stdin.close()
        if proc.wait(): raise RuntimeError('Video encoding failed')


def trial_views(case,mode):
    p=f'{case}/{mode}'
    dashboard = bp.Vertical(
        bp.Horizontal(spatial(p+'/external','External camera'),spatial(p+'/wrist','Wrist witness'),
                      textview(p+'/now','Decision at cursor'),column_shares=[1,1,1.25]),
        bp.Horizontal(bp.Spatial3DView(origin=p+'/world',name='Measured hand path · metres'),
                      bp.Spatial3DView(origin=p+'/latent',name='Mixed state · PCA display'),
                      spatial(p+'/plan_card','Issued motor sequence and current row')),
        bp.Horizontal(chart(p+'/gate','Timing score and threshold' if mode!='fixed' else 'Fixed block phase'),
                      chart(p+'/fingers','Measured finger opening · mm'),
                      chart(p+'/motor','Requested and applied commands')),
        name='Policy',row_shares=[1.18,1,.72])
    signals=bp.Vertical(
        bp.Horizontal(spatial(p+'/coordinates','All 192 mixer coordinates'),chart(p+'/turn','Full-space turn')),
        bp.Horizontal(chart(p+'/commands/action','Requested motor command'),chart(p+'/commands/applied','Applied motor command'),chart(p+'/commands/feedback','Feedback · standardized units')),
        bp.Horizontal(chart(p+'/goals','Native task predicate'),textview(p+'/pipeline','How to read the signals')),name='Signals')
    if case=='bottle':
        camera=bp.Vertical(bp.Horizontal(spatial(p+'/external','Actual policy input'),spatial(p+'/patches','Frame-to-frame patch change')),
            bp.Horizontal(chart(p+'/upstream_change','Change across stages · L2'),textview(p+'/encoding','Encoding and provenance')),name='Vision → mixer')
        return bp.Tabs(dashboard,signals,camera,name=LABEL[mode])
    return bp.Tabs(dashboard,signals,name=LABEL[mode])


def case_views(case):
    watch=bp.Vertical(spatial(case+'/compare','Matched cameras and chunk boundaries'),
        bp.Horizontal(chart(case+'/calls','Actual plan issues · one row per policy'),
                      textview(case+'/guide','What to inspect'),column_shares=[1,.88]),row_shares=[2.2,1],name='Watch')
    return bp.Tabs(watch,*(trial_views(case,m) for m in MODES),name=case.title(),active_tab=0)


def plan_image(plan,age):
    im=Image.new('RGB',(435,238),BASE);draw=ImageDraw.Draw(im)
    ink(draw,(9,8),'20 future controls × 7 motor channels',16,WHITE,True)
    limit=max(float(np.max(abs(plan))),1e-8)
    for col,row in enumerate(plan):
        x=56+18*col
        for j,v in enumerate(row):
            base=np.array((34,44,57));target=np.array((255,167,93) if v>0 else (91,183,252))
            c=tuple(np.round(base+(target-base)*abs(float(v))/limit).astype(int))
            draw.rectangle((x,48+20*j,x+16,65+20*j),fill=c)
    for i,ch in enumerate(MOTOR): ink(draw,(10,49+i*20),ch,13,MUTED)
    x=56+18*age
    draw.rectangle((x-1,45,x+17,186),outline='white',width=2)
    ink(draw,(9,198),f'Cursor = row {age}  ·  blue negative / amber positive',14)
    ink(draw,(9,219),f'Standardized plan units   ·   color scale ±{limit:.2f}',12,MUTED)
    return im


def geom_path(rec,path,series3,calls,t):
    j=np.searchsorted(calls,t,side='right')-1
    s=int(calls[j]);color=ImageColor.getrgb(CHUNKS[j%4])
    # Separate entities preserve completed chunks while the active one grows.
    rec.log(f'{path}/chunk_{j+1:02}',rr.LineStrips3D([series3[max(0,s-1):t+1]],colors=color))
    rec.log(path+'/cursor',rr.Points3D(series3[t:t+1],colors=(255,255,255)))
    if t==s: rec.log(f'{path}/issues/{j+1:02}',rr.Points3D(series3[t:t+1],colors=color))


def log_method(rec,case,mode,d,i):
    p=f'{case}/{mode}'
    m=d['mixed']; calls=d['calls']; n=len(m)
    centered=m-m.mean(0);_,sigma,vt=np.linalg.svd(centered,full_matrices=False)
    vis=centered@vt[:3].T
    var=100*sum(sigma[:3]**2)/sum(sigma**2)
    series(rec,case+'/calls/'+mode,np.full(len(calls),3-i),calls,LABEL[mode],COL[mode],True)
    if mode=='fixed': series(rec,p+'/gate/block_phase',np.arange(n)%20,name='phase')
    else:
        series(rec,p+'/gate/score',d['score'],name='score')
        series(rec,p+'/gate/threshold',np.full(n,d['threshold']),name='threshold')
    series(rec,p+'/fingers/opening',1000*np.abs(d['q'][:,6]-d['q'][:,7]),name='finger joint separation')
    series(rec,p+'/turn/full',d['turn'],name='192-D turn')
    for axis,name in enumerate(MOTOR):
        for k in ['action','applied','feedback']:
            series(rec,f'{p}/commands/{k}/{name}',d[k][:,axis],name=name)
    for ax in (0,6):
        for k in ['action','applied']: series(rec,f'{p}/motor/{k}_{MOTOR[ax]}',d[k][:,ax],name=f'{k} {MOTOR[ax]}')
    for ix,clause in enumerate(json.loads(str(d['goal_clauses']))):
        series(rec,f'{p}/goals/clause_{ix}',d['goal_history'][:,ix].astype(float),name=' '.join(clause))
    rec.log(p+'/world',rr.ViewCoordinates.RIGHT_HAND_Z_UP,static=True)
    sampled={int(t):j for j,t in enumerate(d['frames'])}
    if not d['dense']: doc(rec,p+'/wrist_note','Wrist view unavailable for this archive.',True)
    doc(rec,p+'/pipeline','External RGB → visual encoder → camera features + instruction + measured robot state + previous applied action → temporal mixer (192 coordinates) → timing rule → 140-coordinate token → ordered 20 × 7 plan. Each control uses the current row plus a learned feedback correction. The simulator reports the next observation and goal predicate.\n\nThe coordinate image preserves all 192 entries in row order. Its shared scale is the 99th percentile of absolute values in this run. Blue is negative, amber positive. Raw numerical tensors are in the entity tree under raw.',True)
    if not d['dense']:
        im=Image.new('RGB',(272,272),BASE);ink(ImageDraw.Draw(im),(16,110),'Wrist camera unavailable',17,MUTED)
        rec.log(p+'/wrist',rr.Image(np.asarray(im)),static=True)
    lim=max(np.quantile(np.abs(m),.99),1e-6)
    for t in range(n+1):
        at(rec,t)
        if t in sampled:
            image(rec,p+'/external',d['rgb'][sampled[t]])
            if d['dense']: image(rec,p+'/wrist',d['wrist'][t])
        if t==n:
            doc(rec,p+'/now',f'## {"Placed" if d["success"] else "Time limit"} at tick {n}\n\nFinal observation. The last command was at tick {n-1}.')
            break
        j=int(np.searchsorted(calls,t,side='right')-1);s=int(calls[j]);age=t-s
        geom_path(rec,p+'/world',d['q'][:,:3],calls,t)
        geom_path(rec,p+'/latent',vis,calls,t)
        if t==s:
            rec.log(p+'/raw/path_token',rr.Tensor(d['token'][j]))
            rec.log(p+'/raw/issued_plan',rr.Tensor(d['plan'][j]))
        for key,val in [('mixed_192',m[t]),('robot_state_8',d['q'][t]),('previous_applied_7',d['applied'][t-1] if t else np.zeros(7)),('feedback_standardized',d['feedback'][t]),('requested',d['action'][t]),('applied',d['applied'][t])]:
            rec.log(p+'/raw/'+key,rr.Tensor(val))
        signed=np.clip(m[t].reshape(12,16,1)/lim,-1,1)
        base=np.array([34,44,57]); target=np.where(signed>0,[255,167,93],[91,183,252])
        grid=(base+np.abs(signed)*(target-base)).astype('uint8')
        image(rec,p+'/coordinates',Image.fromarray(grid).resize((256,192),Image.Resampling.NEAREST))
        image(rec,p+'/plan_card',plan_image(d['plan'][j],age))
        if mode=='fixed': gate='Scheduled at phases 0 and 10.'
        else: gate=f"Score {d['score'][t]:+.3f} · threshold {d['threshold']:+.3f}. Second issue allowed at phases 6–14."
        pulse=(str(d['stress'])=='pulse' and int(d['onset'])<=t<int(d['onset'])+6)
        doc(rec,p+'/now',f"### {decision(t,s,mode)}\n\nTick **{t}** · phase **{t%20}** · chunk **{j+1}** · row **{age}/19**\n\n{gate}\n\n192-D turn **{d['turn'][t]:.3f}**. PCA shows {var:.0f}% of this run’s mixed-state variance.\n\n{'Pulse overrides the '+MOTOR[int(d['axis'])]+' command.' if pulse else 'Simulator receives the requested command.'}\n\nFeedback correction norm **{np.linalg.norm(d['feedback'][t]):.3f}** (standardized units).")
    return dict(mode=mode,archive=d['archive'].name,sha256=d['digest'],dense=d['dense'],steps=n,success=bool(d['success']),pca3_variance=float(var)/100)


def log_encoding(rec,case,mode,file):
    path=f'{case}/{mode}'
    with np.load(file) as z:
        err=float(z['max_error'])
        if err>1e-4:
            doc(rec,path+'/encoding',f'Recomputed activations differed from the recorded mixer by up to {err:.3g}. This tab only shows the actual camera.',True)
            return
        desc='bit-for-bit identical' if bool(z['exact']) else f'within {err:.2g} maximum absolute error'
        doc(rec,path+'/encoding',f'The 13,056 DINO coordinates are one scene token and 16 pooled spatial patches. Each becomes 32 coordinates after projection. The predictive visual encoder processes these 17 cells. The sensor layer combines vision, instruction, robot state and previous command. The causal mixer updates the 192-coordinate result. Re-evaluating this pipeline on verified frames reproduced the archived mixed states {desc}.\n\nBrightness is the magnitude of change since the preceding camera frame. Each map uses its own 95th-percentile scale. The maps retain image patch position. Raw tensors and the instruction vector are under raw.',True)
        rec.log(path+'/raw/instruction',rr.Tensor(z['goal']),static=True)
        stages=[('dino',z['dino'].reshape(-1,17,768)),('cells',z['cells']),('predictive',z['predicted_cells'])]
        maps=[]
        for name,arr in stages:
            change=np.linalg.norm(np.diff(arr,axis=0,prepend=arr[:1]),axis=-1)
            series(rec,path+'/upstream_change/'+name,change.mean(1),name=name+' mean cell change')
            maps.append(np.clip(change[:,1:]/max(np.quantile(change[:,1:],.95),1e-8),0,1).reshape(-1,4,4))
        sensors=z['sensor']
        for t in range(len(sensors)):
            at(rec,t)
            im=Image.new('RGB',(454,174),BASE);draw=ImageDraw.Draw(im)
            for i,(name,arr) in enumerate(stages):
                rec.log(path+'/raw/'+name,rr.Tensor(arr[t]))
                pix=maps[i][t,:,:,None]
                grid=(np.array([20,32,45])+pix*np.array([66,186,148])).astype('uint8')
                im.paste(Image.fromarray(grid).resize((136,136),Image.Resampling.NEAREST),(8+i*151,31))
                ink(draw,(8+i*151,7),['DINO','Projection','Visual encoder'][i],14)
            image(rec,path+'/patches',im)
            rec.log(path+'/raw/sensor_before_temporal_mix',rr.Tensor(sensors[t]))


def log_case(rec,case,runs,out):
    assert len({str(r['start']) for r in runs.values()})==1
    assert len({str(r['camera']) for r in runs.values()})==1
    if case=='bottle': guide='At **29** geometry issues a plan. At **34–39** the simulator overrides x. At **54** geometry reaches its compulsory deadline. At **97** check where the bottle is. Direct and fixed continue to 300.'
    else: guide='At **6, 10 and 14** direct, fixed and geometry issue their first interior plan. Direct finishes at **107**, fixed at **115**. Follow geometry through **220** to see the timeout.'
    doc(rec,case+'/guide',guide+'\n\nOpen a policy tab for camera → mixed state → clock → plan → motor feedback. Color changes mark issued plans. The wrist camera is a replay witness. The policy used the external camera.',True)
    if case=='bottle':
        for mode,d in runs.items():
            f=out/'dense'/('signals_'+d['archive'].name)
            if f.is_file(): log_encoding(rec,case,mode,f)
    traces=[log_method(rec,case,m,d,i) for i,(m,d) in enumerate(runs.items())]
    dashboard(rec,case,runs,out)
    return traces


def recovery_views(path, title):
    return bp.Vertical(spatial(path+'/watch','White mug → left plate · five physical branches'),
        bp.Horizontal(chart(path+'/scores','Reader scores at four available retry times'),textview(path+'/guide','Read the fork')),
        name=title,row_shares=[2,1])


def recovery(rec,root,out,key,path):
    folder=root/'dec29_path_recovery'
    w=np.load(folder/'outcomes'/f'{key}.npz'); obs=np.load(folder/'observations'/f'{key}.npz')
    features=np.load(folder/'fresh_features'/f'{key}.npz')
    with np.load(out/'dense'/(key+'_dense.npz')) as src:
        assert np.array_equal(src['hashes'],w['native_hashes'])
        dense=[src['rgb'+str(i)] for i in range(5)]
    for branch,sparse in zip(dense,w['frames']):
        assert np.array_equal(branch[np.linspace(0,len(branch)-1,12,dtype=int)[::3]],sparse)
    for other in (obs,features): assert np.array_equal(w['native_hashes'],other['native_hashes'])
    policies={r['model']:r for r in csv.DictReader((folder/'policy_matrix.csv').open()) if r['id']==key}
    starts=[8,1,3,5,8];ends=w['steps'];pays=w['pay']; prefix=30
    ticks=np.array([1,3,5,8])+prefix
    for k,name in [('full_full_tangent_11','Geometry'),('full_direct_11','Direct')]:
        series(rec,path+'/scores/'+name,[float(policies[k][f'score{phase}']) for phase in (1,3,5,8)],ticks,name)
    choices={model:int(row['option']) for model,row in policies.items()}
    opt=choices['full_full_tangent_11']
    assert opt==choices['full_direct_11']
    guide = ('Both readers chose **retry at +1**. Retries at +1 and +3 missed. Retries at +5 and +8 placed the mug.'
             if opt==1 else 'Both readers chose **continue**. Continuing missed the placement. All four retries placed the mug.')
    doc(rec,path+'/guide',guide+'\n\nSame held-out scene and physical start across the five alternatives. Every control has an actual camera frame. The shared prefix ends separately for each branch. Timeline tick 30 is gripper closure. Scores are recorded at ticks 31, 33, 35 and 38. The recovery primitive uses simulator grasp and plate poses for actuation. The readers only receive causal observations.',True)
    for t in range(len(obs['rgb'])):
        at(rec,t)
        rec.log(path+'/raw/observed_input_559',rr.Tensor(features['x'][t]))
        rec.log(path+'/raw/robot_state',rr.Tensor(obs['q'][t]))
        rec.log(path+'/raw/recorded_command',rr.Tensor(obs['prev'][t]))
    assert all(len(branch)==int(e-start) for branch,start,e in zip(dense,starts,ends))
    movie=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1080x316','-r','10','-i','-','-an','-c:v','libx264','-preset','veryfast','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(out/(path+'.mp4'))],stdin=subprocess.PIPE)
    for tick in range(max(ends)+prefix+1):
        at(rec,tick)
        rel=tick-prefix
        im=Image.new('RGB',(1080,316),BASE);draw=ImageDraw.Draw(im)
        ink(draw,(14,12),'Place the white mug on the left plate',22,WHITE,True)
        ink(draw,(755,16),f'Control {tick}   ·   closure {rel:+d}',15,MUTED)
        for j,start in enumerate(starts):
            x=12+213*j
            label='Continue' if j==0 else f'Retry at +{start}'
            ink(draw,(x,52),label,18,WHITE,True)
            if rel<=start:
                src=obs['rgb'][tick];frame=rel
            else:
                frame=min(rel,int(ends[j]));src=dense[j][frame-start-1]
            im.paste(Image.fromarray(src).resize((197,197)),(x,79))
            status=('PLACED' if pays[j] else 'MISSED') if rel>=ends[j] else ('shared prefix' if rel<=start else 'branch')
            ink(draw,(x,287),f'{status}  ·  photo {frame:+d}',14,'#78dabd' if status=='PLACED' else MUTED)
        image(rec,path+'/watch',im)
        movie.stdin.write(im.tobytes())
    movie.stdin.close()
    if movie.wait(): raise RuntimeError('Recovery video export failed')
    return dict(case=key,closure_tick=prefix,branch_end=ends.tolist(),placed=pays.tolist())


def feature_views():
    return bp.Vertical(bp.Horizontal(spatial('features/rgb','Camera · held-out demonstration'),
        spatial('features/frozen','Frozen INERTIA patches'),spatial('features/joint','Jointly tuned patches')),
        bp.Horizontal(chart('features/turn','Full-space turn'),chart('features/cuts','Chosen boundary'),textview('features/guide','Encoder comparison')),name='Encoder',row_shares=[1.45,1])


def features(rec,root):
    z=np.load(root/'dec29_joint_pixels/feature_examples.npz'); k=3
    doc(rec,'features/guide',f'**24-control held-out demonstration window** (task index {k}). Both encoders see these exact frames. Each square in the 4 × 4 image is one spatial patch. Its color shows three projections of its 128 feature values, with one frozen source basis shared across cameras. Those three components explain {100*z["source_color_variance"]:.1f}% of source patch variance. Colors carry no object or attention labels. Both readers select local tick {int(z["joint3_cut"])}. This window is independent of the native rollout tabs.',True)
    for i,phase in enumerate(('frozen','joint')):
        key=f'{phase}{k}'
        series(rec,'features/turn/'+phase,z[key+'_turn'],name=phase)
        series(rec,'features/cuts/'+phase,[i+1],[int(z[key+'_cut'])],phase,COL[MODES[i]],True)
        for t,grid in enumerate(z[key+'_grid']):
            at(rec,t);image(rec,'features/'+phase,Image.fromarray(grid).resize((224,224),Image.Resampling.NEAREST))
    for t,rgb in enumerate(z[f'rgb{k}']):
        at(rec,t);image(rec,'features/rgb',rgb)


def stove_views():
    return bp.Vertical(bp.Horizontal(*(spatial('stove/'+m,'Frozen encoder · '+LABEL[m]) for m in MODES)),
        bp.Horizontal(chart('stove/calls','Issued plans'),chart('stove/turn','Geometric turn'),textview('stove/guide','Standalone policy')),name='Stove · standalone',row_shares=[1.55,1])


def stove(rec,root):
    p=root/'dec29_joint_deployment/records'
    doc(rec,'stove/guide','**Turn on the stove.** Standalone 2,304-D INERTIA model, frozen camera, initialization 5, seed 11. Each complete 24-control block has two issues. Fixed uses phase 12. Geometry and direct can issue during phases 6–18. Geometry finishes at tick 119. Direct and fixed run to 300. Each camera panel labels its actual capture tick. Photos were stored every eight controls and at termination.',True)
    for i,m in enumerate(MODES):
        f=p/f'goal_07_05_frozen_{m}_11.npz'
        with np.load(f) as z:
            series(rec,'stove/calls/'+m,np.full(len(z['cuts']),3-i),z['cuts'],LABEL[m],COL[m],True)
            if m=='geometry':series(rec,'stove/turn/'+m,z['turn'],name='2,304-D turn')
            for j,name in enumerate(MOTOR):
                series(rec,f'stove/motor/{m}/{name}',z['commands'][:,j],name=name)
            for t,img in zip(z['time'],z['images']):
                at(rec,t);im=Image.new('RGB',(256,293),BASE);im.paste(Image.fromarray(img),(0,0))
                status=('complete' if z['success'] else 'timeout') if t==int(z['steps']) else 'observed'
                ink(ImageDraw.Draw(im),(9,267),f'Tick {t}  ·  {status}',16);image(rec,'stove/'+m,im)


def build(root,out):
    out.mkdir(exist_ok=True,parents=True)
    rec=rr.RecordingStream('Mecka · Robot timing replays')
    layout=bp.Blueprint(bp.Tabs(*(case_views(c) for c in CASES),bp.Tabs(recovery_views('mug_timing','Early vs late retry'),recovery_views('mug_continue','Continue vs retry'),name='Mug recovery'),stove_views(),feature_views(),active_tab=0),
        bp.TimePanel(timeline=CONTROL,fps=10,play_state='Paused',expanded=False),bp.BlueprintPanel(expanded=False),bp.SelectionPanel(expanded=False),auto_views=False)
    path=out/'robot_timing.rrd'
    temporary=path.with_name('building.rrd')
    rec.save(temporary,default_blueprint=layout)
    rec.send_blueprint(layout)
    manifest={}
    for case,prefix in CASES.items():
        runs={m:load_trial(root,out,prefix,m) for m in MODES}
        manifest[case]=log_case(rec,case,runs,out)
        print('Recorded',case,flush=True)
    manifest['mug_timing']=recovery(rec,root,out,'new_task_g04_r3','mug_timing')
    manifest['mug_continue']=recovery(rec,root,out,'new_task_g00_r3','mug_continue')
    features(rec,root);stove(rec,root)
    rec.flush();rec.disconnect()
    temporary.replace(path)
    (out/'replay.json').write_text(json.dumps(manifest,indent=2))
    print(path,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('/media/raghav/HardDrive1/ActionTokenisation'))
    args=p.parse_args()
    build(args.root,args.root/'timing_replay')
