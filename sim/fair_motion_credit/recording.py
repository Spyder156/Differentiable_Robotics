"""Verify and export both directions of a real timing-dependent terminal goal."""
import json
from pathlib import Path
import subprocess
import numpy as np
import rerun as rr
import rerun.blueprint as bp
from protocol import ROOT,digest,record
from evidence import matched


def export(root):
    paths=root/'source/branches';out=root/'reader/recordings';out.mkdir(parents=True,exist_ok=True)
    rows=json.loads((root/'source/release/cases.json').read_text())
    members=[]
    for result,title in (([1,0],'Earlier query alone solves'),([0,1],'Deferred query alone solves')):
        candidates=sorted([r for r in rows if r['eligible'] and r['split']=='fit' and r['goals']==result],key=lambda x:x['id'])
        if candidates:members.append((candidates[0],title))
    assert len(members)==2
    def pane(case,title):
        def line(t,k):
            return bp.Horizontal(*[t(origin=f"/{case['id']}/{s}/{k}",name=label) for s,label in [('now','Earlier query'),('wait','Deferred query')]])
        return bp.Vertical(bp.Tabs(bp.Vertical(line(bp.Spatial2DView,'front'),line(bp.Spatial2DView,'wrist'),name='Live LIBERO cameras'),
            line(bp.TensorView,'issued'),line(bp.Spatial3DView,'wrist_path'),bp.TextDocumentView(origin=f"/{case['id']}/description",name='Selection'),active_tab=0),
            line(bp.TimeSeriesView,'signals'),row_shares=[4,1.5],name=title)
    board=bp.Blueprint(bp.Tabs(*[pane(r,title)for r,title in members],active_tab=0),collapse_panels=True)
    stream=rr.RecordingStream('Mecka · Native credit for a robot action boundary')
    target=out/'native-return.rrd';tmp=out/'native-return.part.rrd';stream.save(tmp,default_blueprint=board);stream.send_blueprint(board)
    entries=[]
    for row,title in members:
        case=row['id'];ft=row['fork'];earlier=paths/(case+'_now.npz');later=paths/(case+'_wait.npz')
        n,diffs=matched(earlier,later,ft,ft);assert n==ft and not any(diffs.values())
        files={}
        for arm,p in [('now',earlier),('wait',later)]:
            prefix=f'/{case}/{arm}'
            with np.load(p) as z:
                q=z['q'];a=z['a'];plans=z['proposal'];launch=z['launch'];ticks=z['film_ticks']
                files[arm]=dict(archive=digest(p),goal=int(z['goal']),controls=len(a),paid=len(launch))
                for j,t in enumerate(ticks):
                    stream.set_time('control',sequence=int(t));stream.log(prefix+'/front',rr.Image(z['film_front'][j]));stream.log(prefix+'/wrist',rr.Image(z['film_wrist'][j]))
                    stream.log(prefix+'/wrist_path/measured',rr.LineStrips3D([q[:t+1,:3]],colors=[[24,139,111]],radii=.002))
                for t,plan in zip(launch,plans):
                    stream.set_time('control',sequence=int(t));stream.log(prefix+'/issued',rr.Tensor(plan,dim_names=['forecast tick','action coordinate']))
                sig={'paid_query':np.isin(np.arange(len(a)),launch),'jaw_command':a[:,-1],
                    'measured_finger_separation_m':np.abs(q[:-1,-2]-q[:-1,-1]),'candidate':np.arange(len(a))==ft,
                    'deferred_candidate':np.arange(len(a))==row['later'],'full_goal':z['clauses'].all(1)}
                idx=z['target_indices']
                if len(idx):sig['goal_entity_held_lift']=(z['grasp'][:,idx]&(z['rise'][:,idx]>=.025)).any(1)
                for k,v in sig.items():
                    stream.send_columns(prefix+'/signals/'+k,indexes=[rr.TimeColumn('control',sequence=np.arange(len(v)))],
                                        columns=rr.Scalars.columns(scalars=v.astype(float)))
                instruction=str(z['task_name'])
        stream.log(f'/{case}/description',rr.TextDocument(instruction+'\n\n'+title+'. Both robots are the same frozen motor on the same verified physical prefix through control '+str(ft)+'. The deferred query occurs at '+str(row['later'])+'. The first eligible source-training example by ID in each opposite-outcome class was selected for illustration. The article includes every enrolled case.'),static=True)
        entries.append(dict(id=case,case_type=title,common_prefix=ft,defer=row['later'],branches=files))
    stream.flush();stream.disconnect();subprocess.run(['rerun','rrd','verify',str(tmp)],check=True);tmp.replace(target)
    record(out/'native-return.json',dict(source=digest(root/'source/release/verified.json'),selection='First strict training row by ID in each direction of terminal disagreement.',sha256=digest(target),examples=entries))
    print(target,target.stat().st_size)
if __name__=='__main__':export(ROOT)
