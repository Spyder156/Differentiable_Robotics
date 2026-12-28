"""Frozen cross-study test on earlier prospective twins and both physical branch outcomes."""
import sys,json
from pathlib import Path
import numpy as np, torch
from fit import MODES,batch,Model,auc
root,archive=map(Path,sys.argv[1:3])
rows=[];labels=[];recovery=[]
for p in sorted((archive/'native').glob('i*.json')):
    stem=p.stem;g=int(stem[1:4]);rep=int(stem[-2:]);o=json.loads(p.read_text())['success']
    with np.load(archive/'prefixes'/(stem+'.npz')) as f,np.load(archive/'tracks'/(stem+'.npz')) as rgb:
        # Last frame is the actual branch decision; preserve interval of two controls.
        sl=slice(1,None,2)
        rows.append(dict(group=g,rep=rep,scenario=0,q=f['proprio'][sl],prev=f['prev_action'][sl],uv=rgb['uv'][sl],height=np.zeros((16,2))))
    labels.extend(o[0]);recovery.extend((o[1][0],o[2][1]))
labels=np.array(labels).astype(int);recovery=np.array(recovery).astype(int)
results={}
for mode in MODES:
    (x,_,_),meta=batch(rows,mode,'cuda');ck=torch.load(root/(mode+'.pt'),map_location='cuda',weights_only=True)
    model=Model(x.shape[-1],mode).cuda();model.load_state_dict(ck['state']);model.eval()
    with torch.no_grad():s,probs,_=model((x-ck['mean'])/ck['std'])
    score=s[:,-1].cpu().numpy();prob=probs[:,-1].sigmoid().cpu().numpy()
    y=labels.reshape(-1,2);sc=score.reshape(-1,2);a=y[:,0]!=y[:,1];order=np.sign((sc[:,0]-sc[:,1])*(y[:,0]-y[:,1]))
    results[mode]=dict(n=int(len(labels)),informative_exact_goal_pairs=int(a.sum()),goal_pair_ranking=float((.5+.5*order[a]).mean()),
        signed_continue_auc=auc(labels,score),head_continue_auc=auc(labels,prob),signed_recovery_advantage_auc=auc(recovery>labels,-score))
(root/'archive_transfer.json').write_text(json.dumps(results,indent=2))
