"""Cross FP32 camera geometry on measured unseen planar command directions."""
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np

from action_frame import frame

HERE=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(HERE/'sim/dec28_action_tangent'))
from compare import AXES, CARDINAL, NEIGHBORS, SHRINKAGES, accuracy, evaluation, jacobian_cost, task_summary, winners, sha, write


def source(root,items,encoder,scale,coordinates):
    values=[]
    for r in items:
        with np.load(root/'precision_physical/features'/(r['key']+'.npz')) as d:
            z=(d['dino32']*scale).astype(np.float16) if encoder=='dino' else d['white32']
            z=z.astype(np.float64)
            if coordinates=='native':z=z/scale
            values.append(z)
    start=np.stack([z[3] for z in values]);end=np.stack([z[4:].reshape(7,2,-1) for z in values])
    effects=end-start[:,None,None]
    return start,effects,np.stack([effects[:,:,0],effects[:,:,1]-effects[:,:,0]],2)


def nearest(x,source,sd):
    # Matches the clock benchmark source-standardized starting-view distance.
    return np.argsort(((x[:,None]-source[None])**2/(sd**2)).sum(2),axis=1,kind='stable')


def val_grid(train,validation,order):
    return [float(np.mean(accuracy(winners(jacobian_cost(validation[:,1:],train[order[:,:k]].mean(1),AXES))))) for k in NEIGHBORS]


def fit(root,design):
    prior=json.loads((root/'counterfactual/protocol.json').read_text())['rows']
    split={s:[r for r in prior if r['split']==s] for s in ('train','validation')}
    out=root/'offgrid';fitted={};params={};spec={}
    with np.load(root/'runtime/projections.npz') as f:
        for encoder,i in [('dino',0),('inertia',2)]:
            scale=np.concatenate([np.linalg.norm(f['basis'+str(i)],axis=0),np.tile(np.linalg.norm(f['basis'+str(i+1)],axis=0),16)]).astype(np.float32)
            for coordinates in ['white','native']:
                (starts,tr,segments),(vx,val,_)=[source(root,items,encoder,scale,coordinates) for items in split.values()]
                sd=starts.std(0).clip(.001);order=nearest(vx,starts,sd)
                transforms=[frame(segments,shrink).astype(np.float64) for shrink in SHRINKAGES]
                for stage in (0,1):
                    trm=tr[:,CARDINAL,stage];vam=val[:,CARDINAL,stage]
                    grids=[val_grid(trm@w,vam@w,order) for w in transforms]
                    ix=int(np.argmax(np.max(grids,axis=1)))
                    for metric,w in [('euclidean',None),('action',transforms[ix])]:
                        grid=val_grid(trm if w is None else trm@w,vam if w is None else vam@w,order)
                        k=NEIGHBORS[int(np.argmax(grid))];tag=f'{encoder}_{coordinates}_{metric}_t{4+4*stage}'
                        fitted[tag]=(encoder,coordinates,scale,stage,starts,sd,trm if w is None else trm@w,w,k)
                        spec[tag]=dict(neighbors=k,val=grid,source_shrink=SHRINKAGES[ix] if w is not None else None,action_shrink_grid=grids if w is not None else None)
                        if w is not None:params[tag]=w
    f=out/'source_frames.npz'
    with f.with_suffix('.pending').open('wb') as blob:np.savez(blob,**params)
    f.with_suffix('.pending').replace(f)
    target=out/'fit_lock.json'
    lock=dict(source=sha(Path(__file__)),common_scoring_code=sha(HERE/'sim/dec28_action_tangent/compare.py'),common_action_metric=sha(Path(__file__).with_name('action_frame.py')),
              source_table=sha(root/'precision_physical/features_source.json'),plan=sha(out/'protocol.json'),target_cohort=sha(design/'protocol.json'),source_frames=sha(f),spec=spec,
              train_keys=[r['key'] for r in split['train']],validation_keys=[r['key'] for r in split['validation']])
    if target.exists():assert json.loads(target.read_text())==lock
    else:write(target,lock)
    return fitted


def run(root):
    from precision_report import estimate
    out=root/'offgrid';data=root.parent/'dec28_clock/continuous'
    design=json.loads((data/'protocol.json').read_text());cases=design['cases'];assert len(cases)==66
    fitted=fit(root,data);print('Source locks stored before fresh scoring',sha(out/'fit_lock.json'),flush=True)
    while not (out/'features.json').is_file():time.sleep(8)
    acts=np.asarray(design['commands_xy'])[5:]/.18;assert acts.shape==(16,2)
    costs={}
    for name,settings in fitted.items():
        enc,coord,s,stage,starts,sd,bank,w,k=settings
        names=('local','global','fixedK16','privileged_same_state')
        arrays={label:[] for label in names}
        for row in cases:
            with np.load(out/'features'/(row['key']+'.npz')) as f:z=f[enc].astype(np.float64)
            if coord=='native':z=z/s
            x=z[0];g=z[1:].reshape(21,2,544)[:,stage]-x
            if w is not None:g=g@w
            order=nearest(x[None],starts,sd)[0]
            for label,cal in [('local',bank[order[:k]].mean(0)),('global',bank.mean(0)),('fixedK16',bank[order[:16]].mean(0)),('privileged_same_state',g[:5])]:
                arrays[label].append(jacobian_cost(g[5:],cal,acts))
        for label,v in arrays.items():costs[name+'__'+label]=np.stack(v)
    costsfile=out/'blind_costs.npz'
    with costsfile.with_suffix('.pending').open('wb') as f:np.savez_compressed(f,**costs)
    costsfile.with_suffix('.pending').replace(costsfile)
    write(out/'choices_lock.json',dict(costs=sha(costsfile),fits=sha(out/'fit_lock.json'),features=sha(out/'features.json'),cases=[r['key'] for r in cases]))
    tables={};compact={}
    for name,matrix in costs.items():
        stage=1 if '_t8__' in name else 0;rows=[]
        for i,r in enumerate(cases):
            with np.load(data/'scenes'/(r['key']+'.npz')) as fp:
                assert np.allclose(fp['actions'][5:,:2]/.18,acts)
                item=evaluation(matrix[i],fp['state'][5:,stage],fp['q'],acts,fp['state'][0,stage])
            rows.append(dict(**item,key=r['key'],suite=r['suite'],task=r['suite']+'_'+str(r['task'])))
        compact[name]=rows;tables[name]={s:task_summary([r for r in rows if s=='all' or r['suite']==s]) for s in ('all','10','90')}
    diff={}
    for coords in ('white','native'):
        for metric in ('euclidean','action'):
            for stage in (4,8):
                for kind in ('local','global','fixedK16','privileged_same_state'):
                    key=f'{coords}_{metric}_t{stage}__{kind}';a=tables['inertia_'+key];b=tables['dino_'+key]
                    diff[key]={s:{measure:estimate(np.array(x['per_task'])-b[s][measure]['per_task']) for measure,x in a[s].items()} for s in ('all','10','90')}
    write(out/'results.json',dict(choices=sha(out/'choices_lock.json'),metrics=tables,paired_inertia_minus_dino=diff,
        independent_unit='22 instructions: ten LIBERO-10, twelve LIBERO-90, with three verified common initializations each. Four- and eight-tick outcomes share each physical trajectory.',
        uniform=dict(exact=.0625,direction=.125,radius=.5,degrees=90)))
    write(out/'scene_scores.json',compact)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();run(a.root)

