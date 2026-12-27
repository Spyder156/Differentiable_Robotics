"""Separate actual hand and finger progress on the exact same frozen camera-goal transitions."""
from collections import defaultdict
from pathlib import Path
import json,sys
import numpy as np
from protocol import ARMS,FAMILIES,save


def analyze(root):
    h=root/'geometry'; idx=json.loads((h/'index.json').read_text()); spec=json.loads((root/'protocol.json').read_text());case={r['key']:r for r in spec['cases']};rows=[]
    with np.load(h/'encoding.npz') as e,np.load(root/'forward.npz') as f:
        lookup={};modes=('raw_euclidean','raw_metric','straight_euclidean','straight_metric');ids=e['ids'].tolist()
        for m in modes:
            v=e[m.split('_')[0]];w=f[m+'_w'];lookup[m]=dict(zip(ids,v@w if w.size else v))
    for key,ix in idx.items():
        task=f'{case[key]["suite"]}_{case[key]["task"]}'
        with np.load(root/'native'/(key+'.npz')) as f:
            Q=f['q'];q0=f['q0'];T=f['goal_q'][:,-1];A=f['actions']
            for i,g in enumerate(FAMILIES):
                seen=set();gt=T[i];goal=ix['goals'][i]
                for a in range(len(ARMS)):
                    states=np.vstack([q0,Q[i,a,3::4]]);dd=1000*np.linalg.norm(states[:,:3]-gt[:3],axis=-1);jaw=1000*np.abs(states[:,6]-states[:,7]);dg=np.abs(jaw-1000*abs(gt[6]-gt[7]));pix=ix['rows'][i][a]
                    for t in range(4):
                        chain=tuple(A[i,a,:t+1]);
                        if chain in seen:continue
                        seen.add(chain);dx=1000*np.linalg.norm(states[t+1,:3]-states[t,:3]);dj=abs(jaw[t+1]-jaw[t]);z={}
                        for m in modes:
                            zz=lookup[m];z[m]=float(np.linalg.norm(zz[pix[t]]-zz[goal])-np.linalg.norm(zz[pix[t+1]]-zz[goal]))
                        rows.append(dict(task=task,family=g,hand=float(dd[t]-dd[t+1]),jaw=float(dg[t]-dg[t+1]),move_hand=float(dx),move_jaw=float(dj),**z))
    result={}
    groups={'any_hand':('hand',lambda r:True),'any_jaw':('jaw',lambda r:True),
            'hand_moves_fingers_quiet':('hand',lambda r:r['move_hand']>2 and r['move_jaw']<1),
            'fingers_move_hand_quiet':('jaw',lambda r:r['move_jaw']>5 and r['move_hand']<2)}
    for name,(axis,include) in groups.items():
        by=defaultdict(list)
        for row in rows:
            if include(row) and abs(row[axis])>.25:by[row['task']].append(row)
        if not by:
            result[name]=dict(n=0,tasks=0);continue
        mm={};cs={}
        for m in modes:
            rs=[]
            for task,rr in sorted(by.items()):
                pv=np.array([r[axis] for r in rr]);vv=np.array([r[m] for r in rr]);rs.append(np.mean(np.where(abs(vv)<=1e-8,.5,pv*vv>0)))
            mm[m]=np.asarray(rs)
        for kind in ('raw','straight'):
            diff=mm[kind+'_metric']-mm[kind+'_euclidean'];boot=np.random.default_rng(13741).integers(0,len(diff),size=(20000,len(diff)));cs[kind]=dict(difference=float(diff.mean()),task95=np.quantile(diff[boot].mean(1),[.025,.975]).tolist())
        result[name]=dict(n=sum(map(len,by.values())),tasks=len(by),task_counts={k:len(v)for k,v in by.items()},direction_agreement={k:float(v.mean()) for k,v in mm.items()},paired=cs)
    save(h/'component_scores.json',dict(definition='Secondary held-out mechanism diagnostic. Use the same prespecified eight task IDs, true full-coordinate distances and distinct recorded edges as the main camera geometry audit. Score agreement with separate hand or finger progress only if physical target error changes by >0.25 mm. Hand-only intervals require measured step movement >2 mm and <1 mm finger change. Finger-only intervals require finger change >5 mm and <2 mm end-effector motion.',results=result))
    from geometry_viewer import render
    render(root,json.loads((h/'paths.json').read_text()),json.loads((h/'scores.json').read_text()))


if __name__=='__main__':analyze(Path(sys.argv[1]))
