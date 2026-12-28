"""On a common native motor tape, test whether a turn is near named acquisition or release."""
import json,time
import numpy as np
import torch
from audit_time import R,turn,write
from paths import PhysicalActor
from joint import JointActor
from protocol_time import sha

def records():
    source=R/'legacy_tapes/native/fixed_11_fixed'
    with np.load(R/'inputs/text_clip.npz') as f:
        language=(f['tokens']*f['mask'][...,None]).sum(1)/f['mask'].sum(1)[:,None]
    cases={}
    for p in sorted(source.glob('*.npz')):
        with np.load(p) as f:
            z=f['z'];q=f['q'];a=f['a'];n=len(a);targets=f['terminals'].astype(int)
            if not len(targets):continue
            hold=f['grasp'][:,targets].any(1);up=hold[1:]&~hold[:-1];down=(~hold[1:])&hold[:-1]
            ticks=np.array([t for t in range(12,n-3) if t%12 in (2,4,6,8,10)])
            if not len(ticks):continue
            ii=(ticks[:,None]+np.arange(-9,1));prev=np.concatenate([np.zeros((1,7),'f'),a[:-1]])
            data={'z':z[ii],'q':q[ii],'u':prev[ii],'t':ii,'lang':language[int(f['task_index'])].astype('f'),
                  'tick':ticks,'suite':str(f['suite']),'task':int(f['task']),'init':int(f['init']),
                  'acquire':np.array([up[t:t+3].any() for t in ticks]),'release':np.array([down[t:t+3].any() for t in ticks]),
                  'aperture_change':np.abs((q[ticks,-2:]-q[ticks-1,-2:])).sum(1),'jaw_command_change':np.abs(prev[ticks,6]-prev[ticks-1,6])}
            cases[p.stem]=data
    return cases

def matched(cases,values,truth):
    equal=[];labs=[];npositive=0;count=0
    for case,d in cases.items():
        vv=values[case];y=d[truth];npositive+=int(y.sum())
        scores=[]
        for phase in [2,4,6,8,10]:
            mask=d['tick']%12==phase;pos=vv[mask&y];neg=vv[mask&~y]
            if not len(pos) or not len(neg):continue
            wins=(pos[:,None]>neg[None,:])+.5*(pos[:,None]==neg[None,:]);scores.extend(wins.mean(1).tolist());count+=wins.size
        if scores:equal.append(float(np.mean(scores)));labs.append(d['suite']+'/'+str(d['task']))
    names=np.unique(labs);tasks=np.array([np.mean([v for v,n in zip(equal,labs) if n==k]) for k in names])
    if not len(tasks):return dict(tasks=0,cases=0,positive_windows=npositive,matched_pairs=0,task_balanced_auc=None,task_ci95=None)
    ci=np.quantile(tasks[np.random.default_rng(501).integers(len(tasks),size=(2000,len(tasks)))].mean(1),[.025,.975])
    return dict(tasks=len(tasks),cases=len(equal),positive_windows=npositive,matched_pairs=count,task_balanced_auc=float(tasks.mean()),task_ci95=ci.tolist(),by_task=dict(zip(names,tasks.tolist())))

@torch.inference_mode()
def calculate(net,source,old):
    scores={k:{} for k in ['within_bend','emitted_bend','conditional_probability','raw_full_bend','measured_finger_speed','previous_jaw_switch']}
    for name,d in source.items():
        vals={k:[] for k in scores}
        for i in range(0,len(d['tick']),48):
            sl=slice(i,i+48);z,q,u,t=[torch.as_tensor(d[k][sl],device='cuda').float() for k in ('z','q','u','t')]
            l=torch.as_tensor(d['lang'],device='cuda').expand(len(z),-1)
            with torch.autocast('cuda',torch.bfloat16):
                raw=turn((z-net.vm)/net.vs)
                if old:
                    pts=[]
                    for j in range(3):
                        k=slice(j,j+8);m,e=net.observe(z[:,k],q[:,k],u[:,k],t[:,k],l);pts.append(e[:,-1])
                    re=turn(e);em=turn(torch.stack(pts,1));logit,_=net.hazard(m,e)
                else:
                    m,e,p,re,valid=net.encode(z,q,u,t*.05,l,clock_view='revised')
                    _,_,_,em,ev=net.encode(z,q,u,t*.05,l,clock_view='emitted')
                    logit=net.clock(m,em if net.variant=='emitted_turn' else re,ev if net.variant=='emitted_turn' else valid)
            for k,v in zip(vals,[re.cpu().numpy(),em.cpu().numpy(),logit.sigmoid().float().cpu().numpy(),raw.cpu().numpy(),d['aperture_change'][sl],d['jaw_command_change'][sl]]):vals[k].extend(v.tolist())
        for k,v in vals.items():scores[k][name]=np.asarray(v)
    return {k:{truth:matched(source,v,truth) for truth in ['acquire','release']} for k,v in scores.items()}

def main():
    out=R/'event_timing';out.mkdir(exist_ok=True)
    rule=dict(endpoint='On each common source-independent original fixed-policy motor tape, rank whether native named-target grasp switches on/off over the next three real controls. Source train threshold never used. Physical labels are analysis-only. Exclude tick<12 and final three controls. Candidate clocks all evaluated on exactly the same exterior/proprio/applied command. Each positive is compared only to negative times on same official task, native initialization and modulo-12 candidate phase. Equal weight per positive within each start, equal-weight mean across starts of each task then across tasks. A physical boundary association is not a counterfactual return benefit.',models=[m for m in ('old_turn','physical_turn','emitted_turn','physical_direct')],seeds=[11,22,33],native='Prior 80 common fixed-policy camera + proprio + native predicate tapes; all models frozen before this diagnostic.')
    write(out/'design.json',rule)
    while not (R/'fit.complete').exists():time.sleep(25)
    src=records();torch.set_num_threads(1)
    for m in rule['models']:
        for seed in rule['seeds']:
            old=m=='old_turn';p=(R/'legacy/models'/f'turn_{seed}.pt') if old else R/'models'/f'{m}_{seed}.pt';dest=out/f'{m}_{seed}.json'
            if dest.exists():continue
            net=(JointActor('turn') if old else PhysicalActor(m)).cuda().eval();net.load_state_dict(torch.load(p,map_location='cpu',weights_only=True)['state'])
            metrics=calculate(net,src,old);write(dest,dict(sha256=sha(p),cases_with_named_targets=len(src),windows=sum(len(x['tick']) for x in src.values()),scores=metrics));print(dest.stem,metrics['within_bend']['acquire']['task_balanced_auc'],flush=True)
    (R/'events.complete').touch()
if __name__=='__main__':main()
