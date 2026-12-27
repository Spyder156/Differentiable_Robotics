"""Test the fixed source effects against realized native camera changes at the same exact states."""
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import json,sys
import numpy as np
from protocol import ARMS,FAMILIES,save
from report import clustered,jaw
from viewer import table

MODES=('raw_euclidean','raw_metric','straight_euclidean','straight_metric')


def analyze(root):
    g=root/'geometry'
    ix=json.loads((g/'index.json').read_text());spec={r['key']:r for r in json.loads((root/'protocol.json').read_text())['cases']}
    camera={};mu={}
    with np.load(g/'encoding.npz') as e,np.load(root/'forward.npz') as f:
        ids=e['ids'].tolist()
        for m in MODES:
            v=e[m.split('_')[0]];w=f[m+'_w'];camera[m]=dict(zip(ids,v@w if w.size else v));mu[m]=f[m+'_mu']
    decisions=[];edges=[];photos=[]
    for name,which in ix.items():
        base={k:spec[name][k] for k in ('suite','task')};seen=set()
        with np.load(root/'native'/(name+'.npz')) as f:
            actions=f['actions'];Q=f['q'];targets=f['goal_q'][:,-1]
            for i,family in enumerate(FAMILIES):
                target=targets[i];goal=which['goals'][i];branches=defaultdict(dict)
                for a in range(len(ARMS)):
                    for t in range(4):
                        prefix=tuple(actions[i,a,:t]);command=int(actions[i,a,t]);key=prefix+(command,)
                        if command in branches[prefix]:continue
                        prev=prefix[-1] if prefix else -1
                        old,new=which['rows'][i][a][t:t+2];q=Q[i,a,t*4+3]
                        observed=float(1000*np.hypot(np.linalg.norm(q[:3]-target[:3]),jaw(q)-jaw(target)))
                        b={'physical_mm':observed,'native_arm':ARMS[a],'tick':t};record={**base,'command':command,'repeat':command==prev}
                        for m in MODES:
                            c=camera[m];effect=mu[m][np.arange(7),(np.arange(7)==prev).astype(int)]
                            change=c[new]-c[old];prediction=effect[command]
                            errors=np.square(change-effect).sum(-1);selected=int(errors.argmin())
                            record[m]=dict(correct=selected==command,sse=float(errors[command]),null_sse=float(np.square(change).sum()))
                            b[m]={'forecast':float(np.linalg.norm(c[goal]-c[old]-prediction)),'measured':float(np.linalg.norm(c[goal]-c[new]))}
                        if key not in seen:seen.add(key);edges.append(record)
                        branches[prefix][command]=b
                for prefix,children in branches.items():
                    for (action_a,a),(action_b,b) in combinations(sorted(children.items()),2):
                        diff=a['physical_mm']-b['physical_mm']
                        if abs(diff)<=.5:continue
                        out={**base}
                        for m in MODES:
                            for stage in ('forecast','measured'):
                                d=a[m][stage]-b[m][stage];out[m+'_'+stage]=float(.5 if abs(d)<1.e-8 else diff*d>0)
                        decisions.append(out)
                        candidates=[]
                        for action,r in ((action_a,a),(action_b,b)):
                            candidates.append(dict(action=action,arm=r['native_arm'],tick=r['tick'],mm=round(r['physical_mm'],2)))
                        preferred={m:{stage:(0 if a[m][stage]<b[m][stage] else 1 if a[m][stage]>b[m][stage] else -1)
                                          for stage in ('forecast','measured')} for m in MODES}
                        photos.append(dict(case=name,goal=family,history=[int(c)for c in prefix],choices=candidates,physically_closer=int(diff>0),preferred=preferred))
    groups=defaultdict(list)
    for r in edges:groups[(r['suite'],r['task'])].append(r)
    scores={};by_mode={}
    for m in MODES:
        per_task=[]
        for (suite,task),rs in groups.items():
            by=defaultdict(list)
            for r in rs:by[r['command']].append(r[m]['correct'])
            per_task.append(dict(suite=suite,task=task,balanced_action_identity=float(np.mean([np.mean(v)for v in by.values()])),
                    r2=1-sum(r[m]['sse']for r in rs)/sum(r[m]['null_sse']for r in rs)))
        by_mode[m]=per_task
        scores[m]={k:clustered([r[k]for r in per_task],per_task)for k in ('balanced_action_identity','r2')}
        for field in ('forecast','measured'):
            scores[m][field]=clustered([r[m+'_'+field]for r in decisions],decisions)
    paired={}
    for rep in ('raw','straight'):
        a=rep+'_metric';b=rep+'_euclidean';pa=by_mode[a];pb=by_mode[b]
        assert [(r['suite'],r['task'])for r in pa]==[(r['suite'],r['task'])for r in pb]
        paired[rep]={k:clustered([x[k]-y[k]for x,y in zip(pa,pb)],pa)for k in ('balanced_action_identity','r2')}
        for k in ('forecast','measured'):
            paired[rep][k]=clustered([r[a+'_'+k]-r[b+'_'+k]for r in decisions],decisions)
    save(g/'forecast_audit.json',dict(scope='Exploratory post-primary mechanism analysis, defined after inspecting overall outcomes and actual endpoint rankings. Frozen models; no additional fitted coefficient. Across unique observed native state-action edges, score seven-way inverse recognition by minimum discrepancy to the source forward models conditional on previous action, balanced within observed commands inside each task. R² is relative to predicting zero image change, equal task weight. At each observed shared-prefix action fork, compare two available sibling commands for a particular goal whose actual next physical errors differ by over 0.5 mm. “Forecast” orders their unseen endpoints by source-predicted visual goal distance; “measured” uses their actually observed endpoint images. The original deployed planner searches multi-command futures; this one-step diagnostic is not a replacement outcome.',physical_tasks=len(groups),edges=len(edges),comparisons=len(decisions),scores=scores,calibrated_minus_ordinary=paired))
    pretty={'raw_euclidean':'DINO, Euclidean','raw_metric':'DINO, calibrated','straight_euclidean':'Straightened, Euclidean','straight_metric':'Straightened, calibrated'}
    out=['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Forecasting an action’s effect</title><style>body{max-width:850px;margin:2rem auto;padding:0 1em;font:17px/1.55 system-ui;color:#203b3c;background:#faf9f5}h1{font:600 2.7rem/1.1 Georgia}table{border-collapse:collapse;width:100%;font-size:.9rem}th,td{padding:.5em;text-align:right;border-bottom:1px solid #ccc}th:first-child,td:first-child{text-align:left}.overflow{overflow:auto}a{color:#176779}</style><main><h1>Can the camera forecast what a command will do?</h1>',
        f'<p>The source response model predicts what four controls should do to the robot image. We compared its predictions with {len(edges)} distinct physical state-action edges across eight LIBERO histories. The four controls were identical across all metrics.</p>',
        table(['Source response model','Identify issued action, balanced','Predicted visual change R²','Closer physical action, forecast','Closer physical action, actual images'],
              [[pretty[m],f'{100*s["balanced_action_identity"]["mean"]:.1f}%',f'{s["r2"]["mean"]:.2f}',f'{100*s["forecast"]["mean"]:.1f}%',f'{100*s["measured"]["mean"]:.1f}%']for m,s in scores.items()]),
        f'<p>At {len(decisions)} pairs of physically executed actions sharing a starting history and a goal, two actions differed by at least 0.5 mm in realized combined hand and jaw error. The last two columns use the same comparisons. Forecast sees the predicted next camera state. Actual images sees both measured next camera states. These one-step results use task-balanced averages.</p>',
        '<p>This exploratory audit followed inspection of the main outcomes. The live benchmark independently evaluates four-command closed-loop planning.</p><p><a href="forecast_audit.json">Definitions and cluster intervals</a> · <a href="index.html">Camera trajectories</a> · <a href="endpoints.html">Endpoint recognition</a></p></main></html>']
    from forecast_viewer import timeline
    html=''.join(out).replace('</main></html>',timeline(photos)+'</main></html>')
    (g/'forecasts.html').write_text(html)


if __name__=='__main__':analyze(Path(sys.argv[1]))
