"""Export a matched pair with both cameras, full applied controls and full-space turn timing."""
from pathlib import Path
import argparse,hashlib,json,subprocess
import numpy as np
import rerun as rr
import rerun.blueprint as bp
from film import decode,pca

def replay(a,b,out,kind):
    rows=[decode(f,kind) for f in (a,b)]
    rec=rr.RecordingStream('Mecka · Learned robot timing')
    names=('A','B');labels=[p.parent.name+' / '+p.stem for p in (a,b)]
    def pair(view,channel,title):
        return bp.Horizontal(*[view(origin=f'/{n}/{channel}',name=labels[i]+' · '+title) for i,n in enumerate(names)],name=title)
    cameras=[pair(bp.Spatial2DView,'exterior','Exterior cameras')]
    if all(row['wrist'] is not None for row in rows):cameras.append(pair(bp.Spatial2DView,'wrist','Wrist cameras'))
    cameras=bp.Vertical(*cameras,name='Two views of each robot')
    views=[pair(bp.Spatial3DView,'pose','Physical hand paths'),pair(bp.Spatial3DView,'latent','Visual trajectories')]
    if kind in ('clock','single_cut'):views.extend([pair(bp.TensorView,'plan','Full ordered motor proposals'),pair(bp.TensorView,'states','Full camera state' if kind=='single_cut' else 'Full enriched states')])
    if kind=="single_cut":views.append(pair(bp.TensorView,"motor_memory","Mixed motor history at each plan"))
    layout=bp.Blueprint(bp.Vertical(bp.Tabs(cameras,*views,active_tab=0),pair(bp.TimeSeriesView,'signals','Plan requests and applied commands'),row_shares=[4,2]),collapse_panels=True)
    tmp=out.with_name(out.stem+'.part.rrd')
    rec.save(tmp,default_blueprint=layout);rec.send_blueprint(layout)
    shared=pca([r['z'] for r in rows])[0] if kind=='single_cut' else None
    for index,(n,row,path) in enumerate(zip(('A','B'),rows,(a,b))):
        p='/'+n
        rec.log(p+'/source',rr.TextDocument('## '+path.stem+'\n'+row['goal']+'\n\nNative success '+str(row['result'])+
            '\n\nController '+path.parent.name+'\n\nArchive SHA-256 '+hashlib.sha256(path.read_bytes()).hexdigest()),static=True)
        for i,t in enumerate(row['ticks']):
            rec.set_time('control',sequence=int(t));rec.log(p+'/exterior',rr.Image(row['rgb'][i]).compress(jpeg_quality=89))
            if row['wrist'] is not None:rec.log(p+'/wrist',rr.Image(row['wrist'][i]).compress(jpeg_quality=89))
        pos=row['q'][:,:3];cuts=list(row['cuts'])+[len(pos)]
        for j,(s,e) in enumerate(zip(cuts,cuts[1:])):
            rec.set_time('control',sequence=int(s));rec.log(p+'/pose/issues/'+str(j),rr.Points3D(pos[s:s+1],radii=.003))
            for t in range(s,e,3):
                rec.set_time('control',sequence=t);rec.log(p+'/pose/chunk_'+str(j),rr.LineStrips3D([pos[s:t+1]],radii=.0015))
                rec.log(p+'/pose/hand',rr.Points3D(pos[t:t+1],radii=.005))
        def scalar(name,x,ticks):
            rec.send_columns(p+'/signals/'+name,indexes=[rr.TimeColumn('control',sequence=ticks)],columns=rr.Scalars.columns(scalars=x))
        launch=np.zeros(len(pos));launch[row['cuts']]=1
        scalar('new_plan',launch,np.arange(len(pos)))
        for i,name in enumerate(('dx','dy','dz','rx','ry','rz','jaw')):
            scalar(name,row['u'][:,i],np.arange(len(pos)))
        for key in ('turn','score','rev'):
            if key in row and len(row[key]):
                y=np.asarray(row[key]).reshape(len(row[key]),-1).mean(1)
                scalar(key,y,row['decision'])
        if kind=='clock':
            with np.load(path) as source:
                for cut,plan in zip(row['cuts'],source['plans']):
                    rec.set_time('control',sequence=int(cut))
                    rec.log(p+'/plan',rr.Tensor(plan,dim_names=['Future command','Motor coordinate']))
                for tick,states in zip(row['decision'],source['enriched']):
                    rec.set_time('control',sequence=int(tick))
                    rec.log(p+'/states',rr.Tensor(states.astype('f'),dim_names=['Observed frame','Enriched coordinate']))
                hist=source['history']
                for j,x in enumerate(hist.T):scalar('goal_clause_'+str(j+1),x.astype('f'),np.arange(len(x)))
        if kind=='single_cut':
            study=path.parents[2]
            cases=json.loads((study/'matched_pairs.json').read_text())
            k=next(i for i,c in enumerate(cases) if c['id']==path.name)
            case=cases[k];tick=int(case['block'])+6
            with np.load(path) as source:
                for j,clause in enumerate(source['clauses'].T):
                    scalar('goal_clause_'+str(j+1),clause.astype('f'),np.arange(len(clause)))
                for cut,plan in zip(source['launch'],source['proposal']):
                    rec.set_time('control',sequence=int(cut));rec.log(p+'/plan',rr.Tensor(plan,dim_names=['Future command','Motor coordinate']))
                for cut,memory in zip(source['launch'],source['memory']):
                    rec.set_time('control',sequence=int(cut));rec.log(p+'/motor_memory',rr.Tensor(memory.astype('f'),dim_names=['Observed action token','Mixed coordinate']))
                for time,zz in enumerate(source['z']):
                    rec.set_time('control',sequence=time);rec.log(p+'/states',rr.Tensor(zz.astype('f'),dim_names=['Camera coordinates']))
                for rule in ('turn','direct'):
                    probabilities=[]
                    for seed in (11,22,33):
                        ck=json.loads((study/'models'/f"{rule}_{1-case['fold']}_{seed}.json").read_text())
                        probabilities.append(ck['outcome_fit'][ck['eval_indices'].index(k)])
                    scalar(rule+'_probability_of_earlier_cut',[np.mean(probabilities)],[tick])
                term=source['terminals']
                if len(term):
                    held=(source['grasp'][:,term]&(source['rise'][:,term]>=.025)).any(1).astype('f')
                    scalar('named_target_held_25mm',held,np.arange(len(held)))
        if row.get('z') is not None and len(row['z'])>=3:
            xy=np.asarray(shared[index] if shared is not None else pca([row['z']])[0][0]);ticks=row['decision'] if kind=='clock' else row['ticks']
            for i,t in enumerate(ticks):
                rec.set_time('control',sequence=int(t));rec.log(p+'/latent/path',rr.LineStrips3D([xy[:i+1]]))
                rec.log(p+'/latent/current',rr.Points3D(xy[i:i+1]))
    rec.flush();rec.disconnect()
    subprocess.run(['rerun','rrd','verify',str(tmp)],check=True);tmp.replace(out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('kind',choices=['reference','clock','joint','single_cut']);p.add_argument('a',type=Path);p.add_argument('b',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();replay(a.a,a.b,a.out,a.kind)
