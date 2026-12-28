"""Strictly prospective first native object-event recognition at eligible timing checks."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from plan_register import ARMS,SEEDS,sha,save

def register(root):
    out=root/'event_anticipation';out.mkdir(exist_ok=True)
    p=out/'protocol.json'
    design=dict(source=sha(root/'protocol.json'),code=sha(Path(__file__)),when="Registered after source fits, before any of this plan-context study's native episodes or outcomes.",
        cohort="All locked natural timing deployments, all 40 enrolled tasks, both initializations and three training seeds. Use each model's observed path as a separate policy cohort. Include every task in the coverage table. No new simulator use.",
        targets="For any named movable goal object, consider first native bilateral grasp, and separately first simultaneous bilateral grasp and >=25mm upward movement from reset. No future-reaching test field enters the controller. Each trajectory has at most one first event of each definition.",
        support="At an actually visited optional age 2,4,6,8 with no event through decision state t, predict first event at t+1,...,t+4 (at 20 Hz, next 0.05 to 0.20 seconds). A positive is observed even if the episode terminates inside the four-tick window. A negative requires four observed controls without the event. Otherwise right-censor the opportunity. A native task without any named movable target is ineligible and counted. Events without any preceding optional decision in the horizon remain in all-event coverage. Test goals, contacts, top-k hindsight and test labels cannot set a threshold.",
        null="For each same trained actor and timing opportunity use its source-validation duration distribution converted to age-conditional hazard. Compare its natural hazard and actual randomized cut with the age-only probability and the identical registered per-phase uniform draw. All alternatives score the natural controller's visited states. This comparison measures associations on those states, not alternative causal simulator futures.",
        reporting="For each domain and task: eligible trajectories, first events, at-risk positive/negative/censored opportunities, timing hits and false triggers, detectable-event coverage and all-event coverage. Estimates of average precision and area under ROC are computed per task then macro-averaged only where both classes exist, reporting task count. Paired task-resample intervals for discrimination gain; within-task/seed/age AUC where both classes exist removes all information from age and seed. Whole-task native success is independently reported.")
    if p.exists():assert json.loads(p.read_text())==design
    else:
        assert not any((root/'native').glob('*/*.npz')), 'Registration must precede new native outcomes'
        save(p,design)

def classification(y,prob):
    y=np.asarray(y,dtype=bool);prob=np.asarray(prob)
    pos=int(y.sum());neg=len(y)-pos
    if not pos or not neg:return None
    rank=rankdata(prob)
    auc=float((rank[y].sum()-pos*(pos+1)/2)/(pos*neg))
    order=np.argsort(-prob,kind='stable');prediction=prob[order];truth=y[order]
    last=np.r_[np.flatnonzero(prediction[:-1]!=prediction[1:]),len(y)-1]
    tp=truth.cumsum()[last];ap=float(np.sum(np.diff(np.r_[0,tp])*tp/(last+1))/pos)
    return [auc,ap]

def trials(root,arm,seed):
    ck=json.loads((root/'locks'/f'{arm}_{seed}.json').read_text())
    d=np.asarray(min(ck['validation'],key=lambda r:r['loss'])['duration'])
    agehaz=d/np.maximum(d[::-1].cumsum()[::-1],1.e-12)
    out={e:[] for e in ('grasp','lift')}
    for f in sorted((root/'native'/f'{arm}_{seed}_learned').glob('*.npz')):
        with np.load(f) as z:
            term=z['terminals'].astype(int);g=z['grasp'][:,term];n=int(z['steps'])
            true={'grasp':g.any(1),'lift':(g&(z['rise'][:,term]>=.025)).any(1)}
            mask=z['active_age']<10;times=z['check_ticks'][mask].astype(int);ages=z['active_age'][mask].astype(int)
            scores=z['hazard'][mask];u=z['uniform'][mask];null=agehaz[ages//2-1]
            assert np.array_equal(z['selected'][mask],u<scores)
            for e,truth in true.items():
                idx=np.flatnonzero(truth);first=int(idx[0]) if len(idx) else None
                end=times+4;at_risk=np.ones(len(times),bool) if first is None else times<first
                y=np.zeros(len(times),bool) if first is None else (times<first)&(first<=end)
                observed=at_risk&((end<=n)|y) if len(term) else np.zeros(len(times),bool)
                prob=scores[observed];baseline=null[observed];draw=u[observed];yy=y[observed]
                facts=dict(key=f.stem,suite=str(z['suite']),task=int(z['task']),seed=seed,eligible=int(len(term)>0),
                           first=first if len(term) else None,reset=bool(len(term) and first==0),at_risk=int(at_risk.sum()) if len(term) else 0,
                           censored=int((at_risk&~observed).sum()) if len(term) else 0,positive=int(yy.sum()),negative=int((~yy).sum()),
                           event_detectable=bool(yy.any()),learned_covered=bool((yy&(draw<prob)).any()),null_covered=bool((yy&(draw<baseline)).any()),
                           learned_hits=int((yy&(draw<prob)).sum()),null_hits=int((yy&(draw<baseline)).sum()),
                           learned_false=int((~yy&(draw<prob)).sum()),null_false=int((~yy&(draw<baseline)).sum()))
                out[e].append((facts,np.c_[ages[observed],yy,prob,baseline,np.full(len(yy),seed)]))
    assert len(out['grasp'])==80
    return out

def grouped(seq):
    info=[t[0] for t in seq];a=np.concatenate([t[1] for t in seq])
    sums={k:sum(v[k] for v in info) for k in ('eligible','reset','at_risk','censored','positive','negative','event_detectable','learned_covered','null_covered','learned_hits','null_hits','learned_false','null_false')}
    sums.update(episodes=len(seq),events=sum(v['first'] is not None for v in info),ineligible=len(seq)-sums['eligible'])
    scores=[classification(a[:,1],a[:,k]) for k in (2,3)]
    phases=[classification(v[:,1],v[:,2]) for i in (2,4,6,8) for s in SEEDS if len(v:=a[(a[:,0]==i)&(a[:,4]==s)])]
    phases=[v[0] for v in phases if v is not None]
    sums.update(readout=scores,mean_within_age_auc=float(np.mean(phases)) if phases else None,eligible_age_strata=len(phases))
    return sums

def run(root):
    out=root/'event_anticipation';spec=json.loads((out/'protocol.json').read_text())
    assert spec['code']==sha(Path(__file__))
    result={};by_episode={};rng=np.random.default_rng(2749)
    for arm in ARMS:
        combined={ev:[] for ev in ('grasp','lift')}
        for seed in SEEDS:
            tr=trials(root,arm,seed)
            for ev in combined:combined[ev]+=tr[ev]
        for ev,seq in combined.items():
            key=arm+'_'+ev;by_episode[key]=[d for d,_ in seq]
            groups={}
            for task in sorted(set((r['suite'],r['task']) for r,_ in seq)):
                groups[task[0]+'/'+str(task[1])]=grouped([t for t in seq if (t[0]['suite'],t[0]['task'])==task])
            tables={}
            for part,keep in [('all',lambda s:True),('familiar',lambda s:s!='10'),('unseen',lambda s:s=='10')]:
                z=grouped([t for t in seq if keep(t[0]['suite'])])
                task=[v for k,v in groups.items() if keep(k.split('/')[0]) and v['readout'][0] is not None]
                if task:
                    m=np.asarray([v['readout'] for v in task]);a=m[:,0]-m[:,1]
                    b=a[rng.integers(len(a),size=(5000,len(a)))].mean(1)
                    z.update(macro_learned=m[:,0].mean(0).tolist(),macro_age=m[:,1].mean(0).tolist(),macro_diff=a.mean(0).tolist(),
                             paired_task_ci=np.quantile(b,[.025,.975],axis=0).tolist())
                within=[v['mean_within_age_auc'] for k,v in groups.items() if keep(k.split('/')[0]) and v['mean_within_age_auc'] is not None]
                z.update(discrimination_tasks=len(task),within_age_tasks=len(within),macro_within_age_auc=float(np.mean(within)) if within else None)
                tables[part]=z
            result[key]=dict(tasks=groups,summary=tables)
    save(out/'cases.json',by_episode);save(out/'results.json',dict(protocol=sha(out/'protocol.json'),metrics=['AUROC','average precision'],comparisons=result))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('mode',choices=['register','score']);a=p.parse_args()
    (register if a.mode=='register' else run)(a.root)

