"""Fit source-only action-value contrasts and seal choices on observed histories."""
from pathlib import Path
import argparse
import json
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from study import ROOT,ARMS,digest,record
from release import SMALL,META,write_npz

METHODS=('constant','time_age','task_time','motion','turn_scalar','turn_vector','combined')
ALPHAS=(1,10,100,1000)
SUITES=('spatial','object','goal','10')
MENUS={'same_calendar':[0,1,3],'all_six':list(range(6)),'matched_extra_query':[2,4,5]}
def columns(*xs):
    return np.column_stack([np.asarray(x,dtype='f8').reshape(len(x),-1) for x in xs])

def features(d):
    age=d['age']; tick=d['fork'];q=d['sensor_q'];p=d['sensor_prev'];held=d['held'];ids=np.arange(len(q))
    horizon=np.asarray([dict(spatial=220,object=280,goal=300).get(s,520)for s in d['suite']])
    t=columns(tick/100,(tick/100)**2,age/10,tick/horizon)
    instruction=np.asarray([[s==other and n==j for other in SUITES[:3] for j in range(6)]for s,n in zip(d['suite'],d['task'])])
    identity=columns(t,instruction,*[d['suite']==s for s in SUITES])
    motion=columns(t,q[:,-1],q[:,-1]-q[:,-3],q[:,-1]-q[:,-6],p[:,-1],p.mean(1),held[ids,age],held[ids,age+3]-held[ids,age])
    scalar=columns(t,d['signed'],d['bend'],d['rank'],d['margin'])
    vector=columns(scalar,d['delta'])
    return dict(constant=np.zeros((len(t),1)),time_age=t,task_time=identity,motion=motion,turn_scalar=scalar,turn_vector=vector,
                combined=columns(identity,motion[:,t.shape[1]:],vector[:,t.shape[1]:],d['mixed']))

def labels(y):
    # Six outcome contrasts plus one binary 'any terminal consequence' diagnostic.
    return np.column_stack((y-y[:,:1],np.ptp(y,axis=1)))

def fit(x,y,alpha):
    mu=x.mean(0);sd=x.std(0);sd[sd<1e-6]=1
    mod=Ridge(alpha=alpha).fit((x-mu)/sd,y)
    return dict(mu=mu,sd=sd,weight=mod.coef_,bias=mod.intercept_)

def predict(f,x):
    return ((x-f['mu'])/f['sd'])@f['weight'].T+f['bias']

def data(split):
    p=ROOT/split/'release'
    with np.load(p/'compact.npz') as z:d=dict(z)
    with np.load(p/'rewards.npz') as z:
        assert np.array_equal(z['ids'],d['id']) and list(z['arms'])==list(ARMS)
        y=z['goals'].astype(float)
    return d,y

def register():
    out=ROOT/'fits';out.mkdir(exist_ok=True)
    record(out/'protocol.json',dict(methods=METHODS,menus=MENUS,alpha=ALPHAS,
        selection='Equal event weight. Pick alpha per method by lowest mean squared validation error across five signed action contrasts and any-consequence indicator (layout26). If tied prefer larger alpha. Fixed selected alpha in leave-one-instruction-out source refits and prospective holdout. Final requirements: common normal as reference, separate paid-query menus, compare strict forks, cumulative endpoint budget, exposure and distinct physical (scene,tick) sensitivity; return decisions are single-fork lookups over real branches.',
        observations='time, plan age and horizon; known source task ID and suite for task/time; motion includes causal robot q and previous or queued commands; turn includes signed scalar, bend norm, causal within-episode rank, clock margin; vector includes all 96 signed coordinates; combined includes motion, task, turn and final 96D contextual vector. No future labels, task-phase or condition at inference.',
        targets='Strict verified common-input real returns, possible +1/0/-1; last target is max return minus min return across all six. This latter event includes changes that worsen performance. Reward criteria separate utility of altering a command sequence from simple sensitivity.',
        evaluator=digest(Path(__file__)),collection=digest(ROOT/'registration.json')),True)

def train():
    register()
    out=ROOT/'fits';tr,y=data('fit');va,yv=data('validation')
    f=features(tr);v=features(va);Y=labels(y);V=labels(yv)
    groups=np.array([s+'_'+str(j) for s,j in zip(tr['suite'],tr['task'])])
    rows={};arrays={};oof={};va_scores={}
    for name in METHODS:
        scores={};saved={}
        for a in ALPHAS:
            saved[a]=fit(f[name],Y,a)
            pred=predict(saved[a],v[name])
            scores[a]=float(np.square((pred-V)[:,1:]).mean())
        choice=min(ALPHAS,key=lambda a:(scores[a],-a))
        oof[name]=np.empty_like(Y)
        for grp in np.unique(groups):
            test=groups==grp
            oof[name][test]=predict(fit(f[name][~test],Y[~test],choice),f[name][test])
        rows[name]=dict(alpha=choice,validation_mse=scores)
        arrays.update({name+'__'+k:value for k,value in saved[choice].items()})
        va_scores[name]=predict(saved[choice],v[name])
    write_npz(out/'weights.npz',arrays);write_npz(out/'source_cv.npz',dict(ids=tr['id'],**oof));write_npz(out/'validation_predictions.npz',dict(ids=va['id'],**va_scores))
    record(out/'lock.json',dict(protocol=digest(out/'protocol.json'),weights=digest(out/'weights.npz'),fitted=rows,
          support={s:digest(ROOT/s/'release/verified.json')for s in ('fit','validation')},source_cv=digest(out/'source_cv.npz'),validation_predictions=digest(out/'validation_predictions.npz')),True)

def seal():
    out=ROOT/'fits';target=ROOT/'test';roster=[c for c in json.loads((ROOT/'roster.json').read_text())if c['split']=='test']
    with np.load(out/'weights.npz') as z:fits=dict(z)
    assert digest(out/'weights.npz')==json.loads((out/'lock.json').read_text())['weights']
    ds=[];missing=[]
    for c in roster:
        # Deliberately specify permitted fields; no terminal flags, post-decision measurements or alternate returns enter this pass.
        with np.load(target/'branches'/(c['id']+'_normal.npz'))as z:
            fork=int(z['fork'])
            if fork<0:missing.append(c['id']);continue
            ds.append(dict(**{k:z[k]for k in SMALL},**{k:c[k]for k in META},fork=fork))
    d={k:np.stack([e[k] for e in ds])for k in ds[0]};values={}
    for n,x in features(d).items():
        fitted={k:fits[n+'__'+k]for k in ('mu','sd','weight','bias')}
        values[n]=predict(fitted,x)
    write_npz(out/'test_predictions.npz',dict(ids=d['id'],**values))
    record(out/'decision_lock.json',dict(registered=len(roster),reached=len(ds),not_reached=missing,scores=digest(out/'test_predictions.npz'),model=digest(out/'lock.json'),lookup='argmax with lowest original menu index for ties; no calibration on target'),True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('register','train','seal'));a=p.parse_args()
    {'register':register,'train':train,'seal':seal}[a.mode]()
