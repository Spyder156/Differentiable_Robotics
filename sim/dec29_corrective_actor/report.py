"""Audit native success, action budgets, dense supervision, model identity and paired task uncertainty."""
from collections import defaultdict
from pathlib import Path
import hashlib,json,sys
import numpy as np
from register import FAMILIES,KINDS,SEEDS,sha,write

def key(c):return f"{c['suite']}_t{c['task']:02d}_i{c['init']:02d}"
def stats(rows,vals):
    per=defaultdict(lambda:defaultdict(list))
    for row,v in zip(rows,vals):per[row['suite'],row['task']][row['init']].append(float(v))
    means=np.array([np.mean([np.mean(v)for v in t.values()])for t in per.values()])
    if not len(means):return None
    boot=np.random.default_rng(65718).choice(means,(10000,len(means))).mean(1)
    return dict(task_mean=float(means.mean()),task95=np.quantile(boot,[.025,.975]).tolist(),n=len(vals),total=float(sum(vals)),tasks=len(means),starts=sum(map(len,per.values())))
def read(root):
    spec=json.loads((root/'protocol.json').read_text());samples=json.loads((root/'sampling.json').read_text())
    source=[];known={}
    for c in spec['source']:
        k=key(c);start=None
        for arm in ('expert','mixed'):
            with np.load(root/c['split']/(k+'_'+arm+'.npz'))as f:
                q=f['q'];p=f['previous'];a=f['applied'];fresh=f['fresh'];teach=f['is_teacher'];tk=f['takeover'];fired=f['teacher_call']
                assert np.array_equal(p[1:],a[:-1]) and np.all(p[0]==0) and len(a)==len(q)==len(teach)
                if start is None:start=f['start'].tolist()
                else:assert start==f['start'].tolist()
                pos=None;j=0
                for t in range(len(a)):
                    if fired[t]:pos=fresh[t];j=0
                    if teach[t]:assert np.array_equal(a[t],pos[j]);j+=1
                source.append(dict(**c,arm=arm,ticks=len(a),teacher_ticks=int(teach.sum()),student_ticks=int((~teach).sum()),takeovers=int(tk.sum()),actual_close_ticks=int((a[:,6]>0).sum()),fresh_gripper_disagreement_with_act=int(((fresh[:,0,6]!=a[:,6])&teach).sum()),success=bool(f['success']),teacher_issued_plans=int(fired.sum())))
                known[k,arm]=teach
    coverage={}
    for arm in FAMILIES:
        windows=samples['windows'][str(('source',arm))];labels=set()
        for k,split,t in windows:
            assert known[k,split][t:t+24].all()
            for i in range(t,t+24):labels.add((k,split,i))
        coverage[arm]=dict(windows=len(windows),label_positions=len(windows)*24,unique_labeled_physical_ticks=len(labels),post_student_windows=sum(a=='mixed'for k,a,t in windows))
    assert coverage['expert']['label_positions']==coverage['corrective']['label_positions']
    rows=[];checks=0;mismatch=[];starts=[]
    for c in spec['test']:
        k=key(c);per={};control=None;shared={};ref=json.loads((root/'test'/(k+'_start.json')).read_text())
        for name in ['teacher','cold_fixed']+[f'{f}_{kind}_{s}'for s in c['seeds']for kind in KINDS for f in FAMILIES]:
            file=root/'test'/(k+'_'+name+'.npz')
            with np.load(file)as d:
                assert d['start'].tolist()==ref and str(d['protocol'])==sha(root/'protocol.json')
                steps=int(d['steps']);ap=d['applied'];cl=d['cut'];q=d['q'];im=d['image_sha'];assert steps==len(ap)==len(cl)==len(q)
                assert np.isin(ap[:,6],[-1,1]).all()and np.max(abs(ap[:,:6]))<=1 and (bool(d['success']) or steps==int(d['max_steps']))
                hc=hashlib.sha256(b'shared reset');localbad=0
                for i in range(steps):
                    iden=hc.digest();digest=(str(im[i]),hashlib.sha256(np.ascontiguousarray(q[i]).tobytes()).hexdigest())
                    if iden in shared:
                        checks+=1
                        if shared[iden]!=digest:
                            localbad+=1
                            if len(mismatch)<50:mismatch.append([k,name,i,shared[iden][0]!=digest[0],shared[iden][1]!=digest[1]])
                    else:shared[iden]=digest
                    hc.update(np.ascontiguousarray(ap[i]).tobytes())
                if name=='teacher':assert np.array_equal(np.flatnonzero(cl),np.arange(0,steps,10))
                else:
                    t=np.flatnonzero(cl)
                    for b in range(steps//24):
                        times=t[(t>=b*24)&(t<(b+1)*24)]-b*24;assert len(times)==2 and times[0]==0 and 6<=times[1]<=18
                if name not in ('cold_fixed','teacher'):
                    ck=json.loads((root/'models'/(name+'.json')).read_text());assert str(d['weight'])==ck['model_sha']
                closed=np.flatnonzero(ap[:,6]>0);per[name]=dict(success=bool(d['success']),steps=steps,calls=int(cl.sum()),first_close=int(closed[0]) if len(closed)else None,close_ticks=len(closed),gripper_switches=int(np.sum(ap[1:,6]!=ap[:-1,6])),shared_prefix_mismatches=localbad,receipt=sha(file))
        starts.append(dict(case=k,start=ref,arms=per))
        for seed in c['seeds']:
            arms={f+'_'+kind:per[f+'_'+kind+'_'+str(seed)]for f in FAMILIES for kind in KINDS};arms.update({a:per[a]for a in ('teacher','cold_fixed')})
            rows.append(dict(suite=c['suite'],task=c['task'],init=c['init'],seed=seed,case=k,arms=arms))
    results={};contrasts={}
    for roster in ['familiar','withheld']:
        for ss in ['all',11,22,33]:
            rr=[r for r in rows if (r['suite']=='10')==(roster=='withheld')and(ss=='all' or r['seed']==ss)]
            tag=f'{roster}_{ss}';methods=list(rr[0]['arms']);results[tag]={m:stats(rr,[r['arms'][m]['success']for r in rr])for m in methods}
            pair=[('corrective_'+k,'expert_'+k)for k in KINDS]+[(f+'_geometry',f+'_direct')for f in FAMILIES]+[(f+'_'+k,f+'_fixed')for f in FAMILIES for k in ('geometry','direct')]
            contrasts[tag]={a+' minus '+b:stats(rr,[int(r['arms'][a]['success'])-int(r['arms'][b]['success'])for r in rr])for a,b in pair}
    total=sum(len(v['arms'])for v in starts);assert total==140 and len(starts)==10 and len(source)==30
    write(root/'scores.json',dict(source=source,supervision=coverage,source_group_counts=samples['counts'],results=results,paired=contrasts,starts=starts,native_rollouts=total,raw_heldout_init_count=4,raw_familiar_init_count=6,shared_control_prefix_observations_compared=checks,shared_prefix_failures=[e for e in mismatch],status='Raw native success. Shared teacher/cold controls physically execute once per start; tables repeat their common outcome to pair with each eligible fit. Task-balanced means weight starts equally before tasks; bootstrap across three familiar/two held-out task IDs is descriptive. Two seeds share only the five first-wave physical starts. Deployment eligibility is paired within each seed.'))
if __name__=='__main__':read(Path(sys.argv[1]))
