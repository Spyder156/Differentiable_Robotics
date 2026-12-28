"""Post-training retrieval of held versus empty lifts on shared, already executed robot trajectories."""
import json,sys
from pathlib import Path
import numpy as np
import torch
from joint import JointActor
from protocol import sha

MODES=('fixed','direct','turn','detached_turn','inertial_turn')
def register(root):
    out=root/'transfer_turns';out.mkdir(exist_ok=True)
    spec=dict(tapes='All 80 physical episodes executed by the fixed seed-11 motor, including failures. All frozen representations see exactly the same inputs. This exploratory analysis was designed after the primary whole-task results. Its ground truth never enters any policy or training objective.',
        selection='Choose every eighth control tick starting at tick 8 where the hand rose at least 5 mm in the last four controls and the preceding four applied jaw commands all requested closure. Label held if the named object is bilaterally grasped and has risen at least 25 mm. Label empty if no object is grasped. Ignore intermediate cases and tasks without a movable named target. For each episode, choose its first eligible tick per label and rise bin (5–15 mm; at least 15 mm).',
        descriptors='Within one observed eight-frame prefix compute signed change of two unit tangents, outgoing tangent, bend magnitude and last state. Score original and standardized INERTIA, actual mixed states, measured pose and applied actions. Each representation is evaluated within its own trained coordinates.',
        retrieval='Gallery excludes the query instruction, uses the same rise bin and is balanced by label when computing mean directions. Scores are independent within each seed. Report within-instruction AUC wherever held and empty queries occur, macro-averaged across those instructions. Random ranking is 0.5. The 80 tapes contain only two starts per task; cross-object-family transfer and matched intervention recognition are separate tests.',
        seeds=[11,22,33],methods=MODES)
    path=out/'protocol.json'
    if path.exists():assert json.loads(path.read_text())==json.loads(json.dumps(spec))
    else:path.write_text(json.dumps(spec,indent=2))
    return out
def windows(root):
    files=sorted((root/'native/fixed_11_fixed').glob('*.npz'));assert len(files)==80
    rows=[];zs=[];qs=[];acts=[];ticks=[];tasks=[];sums={}
    for f in files:
        with np.load(f) as d:
            sums[f.name]=sha(f);g=d['grasp'];rise=d['rise'];q=d['q'];a=d['a'];targets=d['terminals'];seen=set()
            if not len(targets):continue
            z=d['z'].astype('f');prev=np.r_[np.zeros((1,7),'f'),a[:-1]]
            for t in range(8,len(a),8):
                dz=q[t,2]-q[t-4,2]
                if dz<.005 or not np.all(a[t-4:t,6]>0):continue
                if np.any(g[t,targets]&(rise[t,targets]>=.025)):held=True
                elif not g[t].any():held=False
                else:continue
                band=int(dz>=.015);k=held,band
                if k in seen:continue
                seen.add(k);ix=np.arange(t-7,t+1)
                rows.append(dict(tape=f.stem,t=t,instruction=str(d['task_name']),held=held,band=band))
                zs.append(z[ix]);qs.append(q[ix]);acts.append(prev[ix]);ticks.append(ix);tasks.append(int(d['task_index']))
    return rows,[np.asarray(k) for k in (zs,qs,acts,ticks,tasks)],sums
def norm(x):
    return x/np.maximum(1e-8,np.linalg.norm(x,axis=-1,keepdims=True))
def evaluate(path,rows):
    from scipy.stats import rankdata
    direction=norm(np.diff(path,axis=1));d=direction[:,-1]-direction[:,-2]
    variants={'signed_turn':norm(d),'direction':direction[:,-1],'state':norm(path[:,-1]),'magnitude':np.linalg.norm(d,axis=1)}
    tasks=np.array([r['instruction'] for r in rows]);labels=np.array([r['held'] for r in rows]);bins=np.array([r['band'] for r in rows])
    scores={}
    for name,x in variants.items():
        pred=np.full(len(rows),np.nan);means={}
        for task in np.unique(tasks):
            for band in (0,1):
                use=(tasks!=task)&(bins==band);pos=x[use&labels];neg=x[use&~labels];sel=(tasks==task)&(bins==band)
                if not len(pos) or not len(neg) or not sel.any():continue
                if x.ndim==1:
                    pred[sel]=np.abs(x[sel]-neg.mean())-np.abs(x[sel]-pos.mean())
                else:pred[sel]=x[sel]@(norm(pos.mean(0))-norm(neg.mean(0)))
        for task in np.unique(tasks):
            sel=(tasks==task)&np.isfinite(pred);y=labels[sel];p=int(y.sum());n=len(y)-p
            if p and n:means[task]=float((rankdata(pred[sel])[y].sum()-p*(p+1)/2)/(p*n))
        scores[name]=dict(macro_auc=float(np.mean(list(means.values()))) if means else None,
            informative_instructions=len(means),per_instruction=means,scored=int(np.isfinite(pred).sum()))
    return scores
@torch.inference_mode()
def main(root):
    out=register(root);rows,data,hashes=windows(root)
    z,q,u,t,ids=[torch.from_numpy(v).cuda() for v in data]
    with np.load(root/'inputs/text_clip.npz') as b:lang=torch.tensor((b['tokens']*b['mask'][...,None]).sum(1)/b['mask'].sum(1)[:,None],device='cuda',dtype=torch.float32)[ids]
    results={'camera_original':evaluate(data[0],rows),'measured_state':evaluate(data[1],rows),'applied_commands':evaluate(data[2],rows)}
    weights={}
    for m in MODES:
        for seed in (11,22,33):
            key=f'{m}_{seed}';p=root/'models'/(key+'.pt');weights[key]=sha(p)
            assert weights[key]==json.loads((root/'locks'/(key+'.json')).read_text())['weight']
            model=JointActor(m).cuda().eval();model.load_state_dict(torch.load(p,map_location='cpu',weights_only=True)['state'])
            if 'camera_standardized' not in results:results['camera_standardized']=evaluate(((z-model.vm)/model.vs).cpu().numpy(),rows)
            chunks=[]
            for k in range(0,len(rows),16):
                ss=slice(k,k+16)
                with torch.autocast('cuda',dtype=torch.bfloat16):zz=model.observe(z[ss],q[ss],u[ss],t[ss],lang[ss])[1]
                chunks.append(zz.float().cpu().numpy())
            results[key]=evaluate(np.concatenate(chunks),rows)
    d=dict(queries=rows,results=results,weight_sha256=weights,tape_sha256=hashes)
    (out/'scores.json').write_text(json.dumps(d,indent=2,allow_nan=False))
    print('query count',len(rows),'held',sum(r['held'] for r in rows),'instructions',len({r['instruction'] for r in rows}))
    print({k:round(d['signed_turn']['macro_auc'],3) if d['signed_turn']['macro_auc'] is not None else None for k,d in results.items()})
if __name__=='__main__':
    (register if sys.argv[1]=='register' else main)(Path(sys.argv[2]))
