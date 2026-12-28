"""Seal recommendations first, then join measured physical branch outcomes."""
import json,sys
from pathlib import Path
import numpy as np
import torch
import fit
import goal_query as follow
import generic
from native_anchor import AnchorAssets
import importlib.util
r=Path(sys.argv[1]);identity=Path(sys.argv[2]);dest=r/'placements'
source='/workspace/aktok/grasp_branch/policy_code/landmarks.py'
spec=importlib.util.spec_from_file_location('rgb_landmarks',source);lm=importlib.util.module_from_spec(spec);spec.loader.exec_module(lm)
modes=['geometry','scalar','unordered_geometry','unordered_scalar','query_geometry','query_scalar','dino_geometry','dino_scalar']

@torch.inference_mode()
def predictions():
    tracker=lm.LandmarkTracker(identity/'models/landmarks.pt');encoder=AnchorAssets()
    with np.load('/dev/shm/dec27_repr/projections.npz') as f:
        cm,cb,pm,pb=[torch.as_tensor(f[k],device='cuda') for k in ['mu0','basis0','mu1','basis1']]
    allscores={}
    for cohort,groups,reps in [('validation',range(30,34),range(4)),('archived',range(46,50),range(4)),('fresh',range(38,46),range(4,8))]:
        rows=[];ids=[]
        for group in groups:
            for rep in reps:
                uid=f'i{group:03}_s{rep:02}';p=(dest/'forks' if cohort=='fresh' else identity/'prefixes')/(uid+'.npz')
                with np.load(p) as data:
                    rgb=data['rgb'][1::2];q=data['proprio'][1::2];act=data['prev_action'][1::2]
                uv,_=tracker(rgb);z=encoder.vision_batch(rgb)
                dino=torch.cat([(z[:,:768]-cm)@cb,((z[:,768:].reshape(-1,16,768)-pm)@pb).flatten(1)],1).cpu().numpy().astype('e')
                rows.append(dict(group=group,rep=rep%4,scenario=0,uv=uv,dino=dino,q=q,prev=act,height=np.zeros((len(q),2))))
                ids.extend([uid+'_white',uid+'_red'])
        allscores[cohort]={}
        for mode in modes:
            if mode.startswith(('query','unordered')):pack,model=follow.pack,follow.Reader
            elif mode.startswith('dino'):
                pack=generic.generic_batch;model=lambda d,m:fit.Model(d,m.split('_')[-1])
            else:pack,model=fit.batch,fit.Model
            (x,_,_),_=pack(rows,mode,'cuda');ck=torch.load(r/(mode+'.pt'),map_location='cuda',weights_only=True)
            net=model(x.shape[-1],mode).cuda();net.load_state_dict(ck['state']);net.eval()
            signed=net((x-ck['mean'])/ck['std'])[0][:,-1].cpu().numpy()
            allscores[cohort][mode]=dict(zip(ids,map(float,signed)))
    lock={}
    for co in ['archived','fresh']:
        lock[co]={}
        for mode,vals in allscores[co].items():
            ids=sorted(vals);th=float(np.median(list(allscores['validation'][mode].values())))
            half=set(sorted(ids,key=lambda u:(vals[u],u))[:len(ids)//2])
            paired={min(ids[k:k+2],key=lambda u:(vals[u],u))for k in range(0,len(ids),2)}
            lock[co][mode]={u:dict(score=vals[u],threshold=bool(vals[u]<th),budget=u in half,pair=u in paired)for u in ids}
    p=dest/'decisions.json';p.write_text(json.dumps(lock,indent=2,allow_nan=False))

def score():
    lock=json.loads((dest/'decisions.json').read_text());result={}
    for cohort,entries in lock.items():
        table={};zero=[];one=[]
        for mode,rows in entries.items():
            methods={}
            for policy in ['threshold','budget','pair']:
                goals=[];calls=0
                for uid,choice in sorted(rows.items()):
                    stem,color=uid.rsplit('_',1);g=int(color=='red');use=int(choice[policy])
                    f=(dest/'forks' if cohort=='fresh' else identity/'native')/(stem+'.json')
                    a=json.loads(f.read_text())['success'];goals.append(int(a[g+1 if use else 0][g]));calls+=use
                    if mode==modes[0] and policy=='budget':zero.append(int(a[0][g]));one.append(int(a[g+1][g]))
                methods[policy]=dict(success=sum(goals),calls=calls,per_request=goals)
            table[mode]=methods
        result[cohort]=dict(arms=table,total=len(zero),always_continue=sum(zero),always_retry=sum(one),oracle=sum(max(a,b)for a,b in zip(zero,one)))
    (dest/'results.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':
    if sys.argv[3]=='lock':predictions()
    else:score()
