"""Record real three-policy controls, full timing-state tensors and their source-only PCA views."""
from collections import defaultdict
from pathlib import Path
import json
import subprocess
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


def export(root):
    source=root/'fullstep/summary.json'
    assert source.is_file()
    out=root/'reader/recordings';out.mkdir(exist_ok=True)
    names=sorted(p.stem for p in (root/'native/fixed10').glob('*.npz'))
    patterns=defaultdict(list)
    for case in names:
        goals=[]
        for tag in TAGS:
            with np.load(path(root,tag,case))as z:goals.append(int(z['success']))
        patterns[tuple(goals)].append(case)
    assert patterns
    def caption(pattern):
        completed=[name for name,goal in zip(LABELS,pattern) if goal]
        return ' + '.join(completed) if completed else 'All three time out'
    def tab(case,pattern):
        base='/'+case+'/'
        def row(kind,field):
            return bp.Horizontal(*[kind(origin=base+t+'/'+field,name=label) for t,label in zip(TAGS,LABELS)])
        panels=bp.Tabs(bp.Vertical(row(bp.Spatial2DView,'exterior'),row(bp.Spatial2DView,'wrist'),name='Real robot cameras'),
                       row(bp.TensorView,'ordered_plan'),row(bp.Spatial3DView,'measured_wrist'),
                       bp.Horizontal(*[bp.Spatial3DView(origin=base+t+'/projected_turn',name=n)for t,n in zip(TAGS[1:],LABELS[1:])],name='Source PCA of mixed turn'),
                       bp.Horizontal(*[bp.TensorView(origin=base+t+'/full_timing_states',name=n)for t,n in zip(TAGS[1:],LABELS[1:])],name='Full 3 × 96 states'),
                       bp.TextDocumentView(origin='/'+case+'/selection',name='Provenance'),active_tab=0)
        return bp.Vertical(panels,row(bp.TimeSeriesView,'signals'),row_shares=[4,1.4],name=caption(pattern)+' ('+str(len(patterns[pattern]))+' starts)')
    ordered=sorted(patterns,key=lambda p:(p!=(0,1,1),sum(p)in (0,3),p))
    board=bp.Blueprint(bp.Tabs(*[tab(patterns[p][0],p) for p in ordered],active_tab=0),collapse_panels=True)
    stream=rr.RecordingStream('Mecka · Full-space action timing after 240 native-return updates')
    target=out/'trained-policies.rrd';temporary=out/'trained-policies.part.rrd';stream.save(temporary,default_blueprint=board);stream.send_blueprint(board)
    examples=[]
    for pattern in ordered:
        case=patterns[pattern][0]
        files={};prefix_audit={}
        for tag in TAGS:
            p=path(root,tag,case);prefix='/'+case+'/'+tag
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
                    view=json.loads((root/'fullstep/models'/(tag+'.json')).read_text())['display_source_pca']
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
                with np.load(p)as x,np.load(path(root,'fixed10',case))as y:prefix_audit[tag]=before(x,y)
        text=title+'\n\nThe first native case by ID in this completion category was selected after aggregate scoring. Among 80 starts, '+str(len(patterns[pattern]))+' had this pattern. All three conditions use the same fixed action motor. The direct and signed clocks each completed 240 genuine native-return updates. The 3D trace uses the specific observer’s principal directions from source fitting histories; the tensor is its unprojected 96-dimensional input. The full 80-start denominator and other cases are available in the HTML reader.'
        stream.log('/'+case+'/selection',rr.TextDocument(text),static=True)
        examples.append(dict(case=case,instruction=title,finished=[k for k,y in zip(TAGS,pattern)if y],observed_frequency=len(patterns[pattern]),arms=files,paired_prefix=prefix_audit))
    stream.flush();stream.disconnect()
    subprocess.run(['rerun','rrd','verify',str(temporary)],check=True)
    temporary.replace(target)
    record(out/'trained-policies.json',dict(archive=digest(target),summary=digest(source),selection='First sorted ID from each observed three-policy binary outcome pattern across all 80 physical starts. Every observed pattern is represented once. Selection is for inspection only.',denominator=len(names),arm_order=TAGS,all_pattern_counts={''.join(map(str,k)):len(v)for k,v in sorted(patterns.items())},examples=examples))
    print(target,target.stat().st_size,len(examples))


if __name__=='__main__':
    export(ROOT)
