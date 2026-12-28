"""Freeze source-only control heads and issue independent online decisions on novel scenes."""
import json,sys,time
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
import outcome_credit as credit
from native_anchor import AnchorAssets
import goal_query
ROOT=Path(sys.argv[1]);IDENT=Path(sys.argv[2]);OUT=ROOT/'prospective'
def scores(x,path,mode,ablation):
    ck=torch.load(path,weights_only=True);m=goal_query.Reader(x.shape[-1],mode).cuda();m.load_state_dict(ck['model']);m.eval()
    with torch.no_grad():
        v=((x-ck['mu'])/ck['sd']).clone()
        if ablation=='no_camera':v[:,:,:-16]=0
        if ablation=='static_camera':v[:,:,:-16]=v[:,:1,:-16].clone()
        if ablation=='no_goal':v[:,:,-1]=0
        if ablation=='swapped_goal':v[:,:,-1]=-v[:,:,-1]
        return credit.action_score(m,v).cpu().numpy()
def new_inputs(paths,assets,proj):
    cm,cb,pm,pb=proj;rows=[];ids=[]
    for p in paths:
        with np.load(p) as f:q=f['proprio'][1::2];a=f['prev_action'][1::2];rgb=f['rgb'][1::2]
        z=assets.vision_batch(rgb);d=torch.cat([(z[:,:768]-cm)@cb,((z[:,768:].reshape(-1,16,768)-pm)@pb).flatten(1)],1)
        rows.append(dict(group=0,rep=0,scenario=0,uv=np.zeros((len(q),3,2)),dino=d.half().cpu().numpy(),q=q,prev=a,height=np.zeros((len(q),2))))
        ids.extend([p.stem+'_white',p.stem+'_red'])
    return goal_query.pack(rows,'query_geometry','cuda')[0][0],ids
def emit(sc,th):
    pair=sc.reshape(-1,2);retry=np.c_[pair[:,0]>pair[:,1],pair[:,1]>=pair[:,0]].reshape(-1)
    return dict(score=sc.tolist(),paired=retry.tolist(),threshold=(sc>th).tolist(),source_threshold=float(th))
def prepare():
    assets=AnchorAssets()
    with np.load('/dev/shm/dec27_repr/projections.npz') as f:proj=[torch.as_tensor(f[k],device='cuda') for k in ['mu0','basis0','mu1','basis1']]
    x,ids,_=credit.gather(range(30),range(4),None,assets,proj);v,vi,_=credit.gather(range(30,38),range(4),None,assets,proj)
    y=torch.tensor(np.diff(credit.labels(ids),axis=1)[:,0].copy(),device='cuda',dtype=torch.float32);vy=torch.tensor(np.diff(credit.labels(vi),axis=1)[:,0].copy(),device='cuda',dtype=torch.float32)
    modes=['query_geometry','query_scalar'];seeds=[11,22,33];x[:,:,:-16]=0;masked=v.clone();masked[:,:,:-16]=0
    for m in modes:
        for seed in seeds:
            p=OUT/f'no_image_{m}_{seed}.pt'
            if not p.exists():credit.fit_one(x,masked,y,vy,seed,m,p)
    frozen={p.name:sha256(p.read_bytes()).hexdigest() for p in OUT.glob('*.pt')}
    frozen.update(json.loads((ROOT/'outcome_credit/freeze.json').read_text()));(OUT/'inference_freeze.json').write_text(json.dumps(frozen,indent=2))
    while len([p for p in (OUT/'prefixes').glob('*.npz') if not p.stem.endswith('_terminal')])<96:time.sleep(2)
    z,keys=new_inputs(sorted(p for p in (OUT/'prefixes').glob('*.npz') if not p.stem.endswith('_terminal')),assets,proj)
    arm={}
    for m in modes:
        for variant in ['all4','omit3','no_image']:
            for abl in (['full','no_camera','static_camera','no_goal','swapped_goal'] if variant=='all4' else ['full']):
                seq=[];vs=[]
                for seed in seeds:
                    if variant=='no_image':
                        p=OUT/f'no_image_{m}_{seed}.pt'; zz=z.clone();zz[:,:,:-16]=0; vv=masked
                    else:
                        p=ROOT/'outcome_credit'/f'{variant}_{m}_{seed}.pt';zz=z;vv=v
                    score=scores(zz,p,m,abl);cal=scores(vv,p,m,abl);seq.append(score);vs.append(cal)
                    arm[f'{variant}_{m}_{abl}_{seed}']=emit(score,np.median(cal))
                arm[f'{variant}_{m}_{abl}_ensemble']=emit(np.mean(seq,0),np.median(np.mean(vs,0)))
    (OUT/'issued_decisions.json').write_text(json.dumps(dict(ids=keys,arms=arm),indent=2))
def analyze():
    doc=json.loads((OUT/'issued_decisions.json').read_text());a=[];g=[];cond=[];empty=[];lift=[];aperture=[]
    for uid in doc['ids']:
        prefix,color=uid.rsplit('_',1);c=int(color=='red');d=json.loads((OUT/'prefixes'/(prefix+'.json')).read_text());y=d['success']
        a.append([y[0][c],y[1+c][c]]);g.append(d['group']);cond.append(d['condition'])
        empty.append(not any(y[0]));lift.append(max(d['lift_m']));aperture.append(d['aperture'])
    a=np.array(a,int);g=np.array(g);cond=np.array(cond);gain=a[:,1]-a[:,0];dct={}
    for c in ['nominal','wide','offset','all']:
        mask=np.ones(len(a),bool) if c=='all' else cond==c
        idx=np.flatnonzero(mask);res={}
        for k,row in doc['arms'].items():
            rec={}
            for rule in ['paired','threshold']:
                decisions=np.array(row[rule],int);y=a[np.arange(len(a)),decisions]
                rec[rule]=dict(success=int(y[mask].sum()),calls=int(decisions[mask].sum()),by_layout=[int(y[mask&(g==j)].sum()) for j in range(8)])
            res[k]=rec
        options=a[mask];n=len(idx)
        dct[c]=dict(n=n,layouts=8,never=int(options[:,0].sum()),always=int(options[:,1].sum()),oracle=int(options.max(1).sum()),
                     oracle_half=int(options[:,0].sum()+np.sort(gain[mask])[-n//2:].sum()),uniform_half_expected=float(options.mean(1).sum()),
                     neither_mug_placed_if_continued=int(np.sum(np.array(empty)[mask])//2),physical_mean_max_lift_m=float(np.mean(np.array(lift)[mask])),
                     fewer_than_1cm_lift=int(np.sum(np.array(lift)[mask]<.01)//2),median_aperture_m=float(np.median(np.array(aperture)[mask])),arms=res)
    (OUT/'results.json').write_text(json.dumps(dct,indent=2))
if __name__=='__main__':
    if sys.argv[3]=='issue':prepare()
    else:analyze()
