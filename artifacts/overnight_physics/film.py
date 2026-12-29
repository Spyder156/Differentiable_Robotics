"""Construct film strips from native camera frames and shared, plot-only PCA projections."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
from PIL import Image

def contact_sheet(images,file):
    ims=np.asarray(images,dtype='uint8');h,w=ims.shape[1:3];cols=8
    sheet=Image.new('RGB',(cols*w,((len(ims)+cols-1)//cols)*h))
    for i,im in enumerate(ims):sheet.paste(Image.fromarray(im),((i%cols)*w,(i//cols)*h))
    sheet.save(file,'WEBP',quality=82,method=3)
    return dict(url='media/'+file.name,width=w,height=h,cols=cols)
def pca(paths):
    # Shared axes for both versions. No interpolation or reduction is used by the policy.
    flat=np.concatenate([x.reshape(-1,x.shape[-1]).astype('f') for x in paths])
    mean=flat.mean(0);center=flat-mean
    u,s,v=np.linalg.svd(center,full_matrices=False)
    v=v[:3];frac=float(np.sum(s[:3]**2)/max(1e-10,np.sum(s**2)))
    return [((x.astype('f')-mean)@v.T).round(3).tolist() for x in paths],frac

def decode(path,kind):
    with np.load(path) as f:
        if kind=='reference':
            n=len(f['action']);ticks=np.arange(0,n+1,4);z=f['z'][ticks];rgb=f['images'][ticks]
            wrist=f['wrist'];wi=np.minimum(np.arange(len(ticks)),len(wrist)-1)
            return dict(rgb=rgb,wrist=wrist[wi],ticks=ticks,z=z,q=f['q'][:n],u=f['action'],cuts=f['cuts'],
                        result=int(f['success']),ends=n,goal=str(f['instruction']),step_rate=float(f['rate']))
        if kind=='clock':
            return dict(rgb=f['rgb'],wrist=f['wrist'],ticks=f['frame_times'],q=f['robot'],u=f['action'],cuts=f['cuts'],
                        result=int(f['success']),ends=int(f['steps']),goal=str(f['instruction']),step_rate=float(f['rate']),
                        decision=f['decision_ticks'],score=f['margin'],turn=f['turn'],rev=f['previous_token_revision'],
                        z=f['enriched'][:,-1] if len(f['enriched']) else None)
        if kind=='destination':
            q=f['q'];ticks=f['ticks'];physical=q[np.minimum(ticks,len(q)-1)][:,[0,2,1]]
            return dict(rgb=f['rgb'],wrist=f['wrist'],ticks=ticks,z=physical,q=q,u=f['a'],cuts=f['launch'],
                        result=int(f['success']),ends=len(q),goal=str(f['request_name']).replace('_',' '),step_rate=20.,
                        decision=f['candidate'],score=f['p'][:,0],alt=f['p'][:,1],turn=f['bend'][:,0],
                        reason=('requested destination' if f['success'] else ('other destination' if f['wrong'] else 'time limit')))
        if kind=='single_cut':
            ticks=f['frames'];states=f['z'];block=int(f['block'])
            return dict(rgb=f['rgb'],wrist=None,ticks=ticks,z=states[np.minimum(ticks,len(states)-1)],q=f['q'],u=f['a'],cuts=f['launch'],
                        result=int(f['success']),ends=int(f['steps']),goal=str(f['task_name']),step_rate=20.,block=block)
        ticks=f['frames'];z=f['z'][np.minimum(ticks,len(f['z'])-1)]
        return dict(rgb=f['rgb'],wrist=None,ticks=ticks,z=z,q=f['q'],u=f['a'],cuts=f['launch'],result=int(f['success']),
                    ends=int(f['steps']),goal=str(f['task_name']),step_rate=20.,decision=f['boundary_ticks'],score=f['boundary_hazard'],
                    turn=f['turn'])

def record(out,a,b,names,label,kind):
    paths=(a,b);types=('joint','clock') if kind=='released' else (kind,kind)
    rows=[decode(p,t) for p,t in zip(paths,types)];export=[]
    common=kind in ('reference','joint','single_cut')
    if common:proj,fraction=pca([x['z'] for x in rows])
    for i,(p,r) in enumerate(zip(paths,rows)):
        stem=hashlib.sha256((str(p)+'native-rgb-v1').encode()).hexdigest()[:14]
        im=contact_sheet(r['rgb'],out/'media'/(stem+'.webp'))
        wrist=contact_sheet(r['wrist'],out/'media'/(stem+'_w.webp')) if r['wrist'] is not None else None
        ticks=(r.get('decision',[]) if kind=='clock' else r['ticks'])
        coords=proj[i] if common else []
        # Separate trained mixers may use different coordinates. Do not superpose their PCA axes.
        if kind=='released':
            ticks=np.arange(0,len(r['q']),4);coords=r['q'][ticks][:,[0,2,1]].round(5).tolist()
        elif kind=='destination':coords=r['z'].round(5).tolist()
        elif not common and r['z'] is not None and len(r['z'])>=3:
            single,_=pca([r['z']]);coords=single[0]
        export.append(dict(name=names[i],camera=im,wrist=wrist,ticks=r['ticks'].tolist(),cuts=r['cuts'].tolist(),
            controls=np.asarray(r['u']).round(3).tolist(),gripper=np.asarray(r['q'][:,6:]).round(4).tolist(),
            outcome=r['result'],outcome_label=r.get('reason'),alternate_probability=np.asarray(r.get('alt',[])).round(4).tolist(),steps=r['ends'],seconds=r['step_rate'],decision=np.asarray(r.get('decision',[])).tolist(),
            score=np.asarray(r.get('score',[])).round(4).tolist(),turn=np.asarray(r.get('turn',[])).round(4).tolist(),
            revision=np.asarray(r.get('rev',[])).round(5).tolist(),coords=coords,trajectory_ticks=list(map(int,ticks))))
    return dict(label=label,goal='  /  '.join(r['goal'] for r in rows) if kind=='destination' else rows[0]['goal'],kind=kind,names=names,paths=export,
                projection=('shared native visual features' if common else 'independent enriched coordinates per trained model'),
                variance=fraction if common else None,block=rows[0].get('block'))
def examples(root,out):
    out.mkdir(parents=True,exist_ok=True);(out/'media').mkdir(exist_ok=True)
    clips=[];clock=root/'clock';joint=root/'joint'
    for cond in ['object_t00_i16','spatial_t02_i16']:
        a,b=[clock/'reference'/(cond+'_'+s+'.npz') for s in ['clean','force']]
        if a.exists() and b.exists():clips.append(record(out,a,b,['Clean','Applied force'],'Source control · '+cond,'reference'))
    def add_examples(base,names,kind):
        a,b=(base/x for x in names)
        seen=set()
        for path in sorted(a.glob('*.npz')):
            other=b/path.name
            if not other.exists():continue
            with np.load(path) as f,np.load(other) as g:result=(int(f['success']),int(g['success']))
            if result in seen:continue
            seen.add(result);label={(1,0):'First method wins',(0,1):'Second method wins',(1,1):'Both succeed',(0,0):'Both miss'}[result]
            clips.append(record(out,path,other,names,label+' · '+path.stem,kind))
    add_examples(clock/'rollout',['prefix_turn','prefix_direct'],'clock')
    add_examples(joint/'native',['turn_11_turn','direct_11_direct'],'joint')
    # Predetermined examples from both competing-destination worlds, irrespective of outcome.
    goalbase=root/'goal_binding/native/turn_11_own'
    for pair,origin,names in [('bowl',8,['Bowl to plate','Bowl to stove']),('bottle',9,['Bottle to rack','Bottle to cabinet'])]:
        twins=[goalbase/f'{pair}_{origin}_9_{choice}.npz' for choice in (0,1)]
        if all(f.exists() for f in twins):
            clips.append(record(out,*twins,names,'Same world, two destinations · '+pair,'destination'))
    cut=root/'single_cut'
    if (cut/'verified.json').is_file():
        rows=json.loads((cut/'matched_pairs.json').read_text())
        for outcome,title in [((1,0),'Earlier replan rescues the task'),((0,1),'Earlier replan spoils the task')]:
            candidates=sorted(r['id'] for r in rows if (r['early'],r['late'])==outcome)
            if candidates:
                name=candidates[0]
                clips.append(record(out,cut/'native/early'/name,cut/'native/late'/name,['Earlier replan','Stock timing'],title+' · '+name.removesuffix('.npz'),'single_cut'))
    # Compare deployment systems on the same measured optics and robot feedback.
    # Select the first alphabetical case in each observed outcome cell, using a single fixed motor seed.
    strong=joint/'strong_native/turn_11_turn'
    recorded={}
    for folder in ('rollout','replication'):
        for f in sorted((clock/folder/'full10').glob('*_clean.npz')):
            key=f.name.replace('_clean.npz','.npz')
            if (strong/key).is_file():recorded[key]=f
    first={}
    for name,baseline in sorted(recorded.items()):
        with np.load(strong/name) as a,np.load(baseline) as b:
            assert a['start'][1:].tolist()==b['initial_sensors'].tolist()
            result=bool(a['success']),bool(b['success'])
            first.setdefault(result,(strong/name,baseline))
    for result,(a,b) in first.items():
        caption={(True,False):'Geometric ACT alone solved',(False,True):'Released policy alone solved',
                 (True,True):'Both solved',(False,False):'Both missed'}[result]
        clips.append(record(out,a,b,['Geometric ACT · exterior camera','Released π0.5 · exterior and wrist'],
                            caption+' · '+a.stem,'released'))
    (out/'clips.json').write_text(json.dumps(clips,separators=(',',':')))
    return clips
if __name__=='__main__':
    r=Path(sys.argv[1]);print(len(examples(r,r/'reader')),'matched clips')
