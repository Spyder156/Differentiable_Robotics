"""Record real three-policy controls, full timing-state tensors and their source-only PCA views."""
import argparse
from collections import defaultdict
from pathlib import Path
import json
import subprocess
import sys
import shutil
import numpy as np
import rerun as rr
import rerun.blueprint as bp

from protocol import ROOT,digest,record
from prefix_audit import before

TAGS=('fixed10','full_direct','full_turn')
LABELS=('Fixed ten','Trained direct','Trained signed turn')


def path(root,tag,case):
    directory=root/'native' if tag=='fixed10' else root/'fullstep/native'
    return directory/tag/(case+'.npz')


def export(root,replication=False):
    tags=('fixed10','masked_turn','true_turn') if replication else TAGS
    labels=('Fixed ten','Masked signed','Reward-trained signed') if replication else LABELS
    raw=root/'mature_replication/native' if replication else root/'native'
    source=root/('mature_replication/summary.json' if replication else 'fullstep/summary.json')
    output_name='mature-replication' if replication else 'trained-policies'
    title_text='Mecka · Signed timing on two entirely new layouts' if replication else 'Mecka · Full-space action timing after 240 native-return updates'
    fit_scope=('The same signed observation model received 60 matched updates, with measured or masked terminal credit. The actor is the mature 9,600-update fixed base.' if replication else 'The direct and signed clocks each completed 240 genuine native-return updates.')
    def case_path(tag,case):
        return raw/tag/(case+'.npz') if replication else path(root,tag,case)
    def observer_file(tag):
        return root/'mature/fits'/(tag+'_11.json') if replication else root/'fullstep/models'/(tag+'.json')
    assert source.is_file()
    out=root/'reader/recordings';out.mkdir(exist_ok=True)
    names=sorted(p.stem for p in (raw/'fixed10').glob('*.npz'))
    assert len(names)==80
    patterns=defaultdict(list)
    for case in names:
        goals=[]
        for tag in tags:
            with np.load(case_path(tag,case))as z:goals.append(int(z['success']))
        patterns[tuple(goals)].append(case)
    assert patterns
    def caption(pattern):
        completed=[name for name,goal in zip(labels,pattern) if goal]
        return ' + '.join(completed) if completed else 'All three time out'
    def tab(case,pattern):
        base='/'+case+'/'
        def row(kind,field):
            return bp.Horizontal(*[kind(origin=base+t+'/'+field,name=label) for t,label in zip(tags,labels)])
        panels=bp.Tabs(bp.Vertical(row(bp.Spatial2DView,'exterior'),row(bp.Spatial2DView,'wrist'),name='Real robot cameras'),
                       row(bp.TensorView,'ordered_plan'),row(bp.Spatial3DView,'measured_wrist'),
                       bp.Horizontal(*[bp.Spatial3DView(origin=base+t+'/projected_turn',name=n)for t,n in zip(tags[1:],labels[1:])],name='Source PCA of mixed turn'),
                       bp.Horizontal(*[bp.TensorView(origin=base+t+'/full_timing_states',name=n)for t,n in zip(tags[1:],labels[1:])],name='Full 3 × 96 states'),
                       bp.TextDocumentView(origin='/'+case+'/selection',name='Provenance'),active_tab=0)
        return bp.Vertical(panels,row(bp.TimeSeriesView,'signals'),row_shares=[4,1.4],name=caption(pattern)+' ('+str(len(patterns[pattern]))+' starts)')
    ordered=sorted(patterns,key=lambda p:(p!=(0,1,1),sum(p)in (0,3),p))
    board=bp.Blueprint(bp.Tabs(*[tab(patterns[p][0],p) for p in ordered],active_tab=0),collapse_panels=True)
    stream=rr.RecordingStream(title_text)
    target=out/(output_name+'.rrd');temporary=out/(output_name+'.part.rrd');stream.save(temporary,default_blueprint=board);stream.send_blueprint(board)
    examples=[]
    for pattern in ordered:
        case=patterns[pattern][0]
        files={};prefix_audit={}
        for tag in tags:
            p=case_path(tag,case);prefix='/'+case+'/'+tag
            with np.load(p)as z:
                n=int(z['steps']);faces=z['frames'];q=z['q'];action=z['a'];issued=z['launch'];plans=z['proposal']
                files[tag]=dict(sha256=digest(p),goals=int(z['success']),paid=len(issued),steps=n)
                for j,t in enumerate(faces):
                    stream.set_time('control',sequence=int(t))
                    stream.log(prefix+'/exterior',rr.Image(z['front'][j]));stream.log(prefix+'/wrist',rr.Image(z['wrist'][j]))
                    stream.log(prefix+'/measured_wrist/path',rr.LineStrips3D([q[:min(t+1,len(q)),:3]],colors=[[18,127,101]],radii=.002))
                for t,plan in zip(issued,plans):
                    stream.set_time('control',sequence=int(t));stream.log(prefix+'/ordered_plan',rr.Tensor(plan,dim_names=['ordered control','native axis']))
                s=dict(paid_query=(np.arange(n)[:,None]==issued).any(1),jaw=action[:,-1],target_goal=z['clauses'].all(1))
                ids=z['terminals'].astype(int)
                if len(ids):s['named_target_held_25mm']=(z['grasp'][:,ids] & (z['rise'][:,ids]>.025)).any(1)
                for k,v in s.items():
                    stream.send_columns(prefix+'/signals/'+k,indexes=[rr.TimeColumn('control',sequence=np.arange(len(v)))],columns=rr.Scalars.columns(scalars=v.astype(float)))
                if tag!='fixed10':
                    view=json.loads(observer_file(tag).read_text())['display_source_pca']
                    points=z['candidate_points'].astype(float);times=z['candidate_ticks']
                    projected=(points-np.asarray(view['mean']))@np.asarray(view['basis']).T
                    for j,t in enumerate(times):
                        stream.set_time('control',sequence=int(t))
                        stream.log(prefix+'/projected_turn/path',rr.LineStrips3D([projected[j]],colors=[[32,122,103]]))
                        stream.log(prefix+'/projected_turn/points',rr.Points3D(projected[j],colors=[[132,170,153],[75,149,127],[4,92,75]],radii=.017))
                        stream.log(prefix+'/full_timing_states',rr.Tensor(points[j].astype('f'),dim_names=['ordered state','mixed coordinate']))
                    margin=z['utility'][times]-float(z['threshold'])
                    stream.send_columns(prefix+'/signals/source_calibrated_margin',indexes=[rr.TimeColumn('control',sequence=times)],columns=rr.Scalars.columns(scalars=margin))
                title=str(z['task_name'])
            if tag!='fixed10':
                with np.load(p)as x,np.load(case_path('fixed10',case))as y:prefix_audit[tag]=before(x,y)
        text=title+'\n\nThe first native case by ID in this completion category was selected after aggregate scoring. Among 80 starts, '+str(len(patterns[pattern]))+' had this pattern. All three conditions use the same fixed action motor. '+fit_scope+' The 3D trace uses the specific observer’s principal directions from source fitting histories; the tensor is its unprojected 96-dimensional input. The full 80-start denominator and other cases are available in the HTML reader.'
        stream.log('/'+case+'/selection',rr.TextDocument(text),static=True)
        examples.append(dict(case=case,instruction=title,finished=[k for k,y in zip(tags,pattern)if y],observed_frequency=len(patterns[pattern]),arms=files,paired_prefix=prefix_audit))
    stream.flush();stream.disconnect()
    subprocess.run([shutil.which('rerun') or str(Path(sys.executable).with_name('rerun')),'rrd','verify',str(temporary)],check=True)
    temporary.replace(target)
    record(out/(output_name+'.json'),dict(archive=digest(target),summary=digest(source),selection='First sorted ID from each observed three-policy binary outcome pattern across all 80 physical starts. Every observed pattern is represented once. Selection is for inspection only.',denominator=len(names),arm_order=tags,all_pattern_counts={''.join(map(str,k)):len(v)for k,v in sorted(patterns.items())},examples=examples))
    print(target,target.stat().st_size,len(examples))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--replication',action='store_true');export(ROOT,p.parse_args().replication)
