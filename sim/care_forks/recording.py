"""Export real opposite outcomes and the within-plan phases that produced them."""
from pathlib import Path
import json
import subprocess
import sys
import numpy as np
import rerun as rr
import rerun.blueprint as bp
from study import ROOT,ARMS,digest,record

def create(split='test'):
    root=ROOT/split;out=ROOT/'reader/recordings';out.mkdir(exist_ok=True,parents=True)
    cases=sorted((r for r in json.loads((root/'release/cases.json').read_text())if r['strict']),key=lambda r:r['id'])
    specs=[('Slow rescues',lambda y:y[1]>y[0],('normal','slow')),('Slow spoils',lambda y:y[1]<y[0],('normal','slow')),
           ('Hold and refresh interaction',lambda y:y[0]==y[3]==y[4] and y[2]!=y[0],('normal','hold','normal_refresh','hold_refresh'))]
    entries=[]
    for title,rule,arms in specs:
        options=[r for r in cases if rule(r['goals'])]
        if options:entries.append((title,options[0],arms,len(options)))
    if not entries:entries=[('First strict fork',cases[0],('normal','slow','hold_refresh'),len(cases))]
    def pane(title,r,arms):
        def row(view,leaf):
            return bp.Horizontal(*[view(origin='/'+r['id']+'/'+a+'/'+leaf,name=a.replace('_',' '))for a in arms])
        return bp.Vertical(bp.Tabs(bp.Vertical(row(bp.Spatial2DView,'front'),row(bp.Spatial2DView,'wrist'),name='Native cameras'),
            row(bp.TimeSeriesView,'signals'),row(bp.TensorView,'plan'),row(bp.Spatial3DView,'position'),active_tab=0),name=title)
    board=bp.Blueprint(bp.Tabs(*[pane(t,r,a)for t,r,a,_ in entries],active_tab=0),collapse_panels=True)
    stem='care-forks' if split=='test' else split+'-care-forks'
    stream=rr.RecordingStream('Mecka · ACT plan progress and physical care');tmp=out/(stem+'.part.rrd');dest=out/(stem+'.rrd');stream.save(tmp,default_blueprint=board);stream.send_blueprint(board)
    result=[]
    for title,r,arms,n in entries:
        source={}
        for a in arms:
            p=root/'branches'/(r['id']+'_'+a+'.npz');base='/'+r['id']+'/'+a
            with np.load(p)as z:
                q=z['q'];u=z['a'];ticks=z['frames'];la=z['launch'];tar=z['targets']
                source[a]=dict(sha=digest(p),goal=int(z['goal']),steps=len(u),paid_queries=len(la))
                for j,t in enumerate(ticks):
                    stream.set_time('control',sequence=int(t));stream.log(base+'/front',rr.Image(z['front_film'][j]));stream.log(base+'/wrist',rr.Image(z['wrist_film'][j]));stream.log(base+'/position/measured',rr.LineStrips3D([q[:t+1,:3]],colors=[[19,132,98]],radii=.002))
                for t,plan in zip(la,z['proposal']):
                    stream.set_time('control',sequence=int(t));stream.log(base+'/plan',rr.Tensor(plan,dim_names=['Native future control','Arm + gripper command']))
                signals=dict(active_plan_phase=z['phase'],phase_advance=z['advance'],jaw=u[:,6],extra_or_regular_query=np.isin(np.arange(len(u)),la),fork=np.arange(len(u))==r['fork'],goal=z['clauses'].all(1))
                if len(tar):signals['measured_held_lift']=(z['grasp'][:,tar]&(z['rise'][:,tar]>=.025)).any(1)
                for k,vals in signals.items():stream.send_columns(base+'/signals/'+k,indexes=[rr.TimeColumn('control',sequence=np.arange(len(vals)))],columns=rr.Scalars.columns(scalars=np.asarray(vals,dtype=float)))
        result.append(dict(classification=title,support=n,id=r['id'],fork=r['fork'],sources=source))
    stream.flush();stream.disconnect();subprocess.run([str(Path(sys.executable).with_name('rerun')),'rrd','verify',str(tmp)],check=True);tmp.replace(dest)
    record(out/(stem+'.json'),dict(sha=digest(dest),split=split,selected='First strict case in the specified split and outcome class (lexicographic ID). The browser viewer includes every enrolled branch.',examples=result))
if __name__=='__main__':create()
