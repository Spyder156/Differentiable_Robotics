"""Score physically reached goal states and build a portable local native-trajectory viewer."""
from base64 import b64encode
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import argparse,json
import numpy as np
from PIL import Image

from protocol import ARMS, FAMILIES, save, sha


def jaw(q):return np.abs(q[...,6]-q[...,7])


def jpg(frame):
    b=BytesIO();Image.fromarray(frame).resize((152,152),Image.Resampling.LANCZOS).save(b,'JPEG',quality=83)
    return 'data:image/jpeg;base64,'+b64encode(b.getvalue()).decode()


def clustered(values,rows):
    vals=np.asarray(values,dtype=float);groups=defaultdict(list)
    for i,r in enumerate(rows):groups[(r['suite'],r['task'])].append(i)
    means=np.array([vals[ix].mean() for ix in groups.values()]);rng=np.random.default_rng(482819)
    ci=np.quantile(means[rng.integers(0,len(means),size=(20000,len(means)))].mean(1),[.025,.975]).tolist()
    return dict(mean=float(means.mean()),sum=float(vals.sum()),task95=ci,tasks=len(means),n=len(vals))


def main(root,partial):
    casefiles=root/'viewer_cases';casefiles.mkdir(exist_ok=True);spec=json.loads((root/'protocol.json').read_text());rows=[];cases=[];audits=[]
    secondary={};native=root/'native';additional=root/'penalty/native';errors=[]
    for case in spec['cases']:
        name=case['key'];file=native/(name+'.npz');cache_file=casefiles/(name+'.json');js=casefiles/(name+'.js')
        if not file.exists():
            if not partial:errors.append(name)
            continue
        # Once the first pass validated and cached the lossless trajectory content, only reload if its size changed.
        if cache_file.is_file() and js.is_file():
            cached=json.loads(cache_file.read_text());assert cached['bytes']==file.stat().st_size
        else:
            with np.load(file) as f:
                frames=f['rgb'];goals=f['goal_rgb'];states=f['q'];goalq=f['goal_q'];actions=f['actions'];q0=f['q0'];task=str(f['task_name'])
                assert states.shape==(5,len(ARMS),16,8) and actions.shape==(5,len(ARMS),4)
                oracle=ARMS.index('oracle');assert np.array_equal(states[:,oracle],goalq) and np.array_equal(frames[:,oracle],goals)
                assert (f['end_receipts'][:,oracle]==f['goal_end_receipts']).all()
                assert all(np.array_equal(frames[i,j,0],f['start']) for i in range(5) for j in range(len(ARMS)))
                receipt=f['start_receipt'].tolist(); prefix=f['shared_prefix_checks'].tolist();done=f['native_task_done']
                visuals={};case_rows=[];store={}
                def publish(im):
                    key=sha256(im.tobytes()).hexdigest()[:16]
                    if key not in store:store[key]=jpg(im)
                    return key
                for i,goal in enumerate(FAMILIES):
                    qg=goalq[i,-1];im=goals[i,-1];d0=float(1000*np.linalg.norm(q0[:3]-qg[:3]));j0=float(1000*abs(jaw(q0)-jaw(qg)))
                    row=dict(case=name,panel=case['panel'],suite=case['suite'],task=case['task'],init=case['init'],goal=goal,
                             earlier_72_task_ids=case['earlier_72_task_ids'],start_ee_mm=d0,start_jaw_mm=j0,initial_hit=bool(d0<=5 and j0<=5),arms={})
                    rv={};changed=np.max(np.abs(im.astype('i2')-frames[i,0,0].astype('i2')),axis=-1)>8
                    for j,arm in enumerate(ARMS):
                        q=states[i,j,[3,7,11,15]];ee=np.linalg.norm(q[:,:3]-qg[:3],axis=-1)*1000;grip=np.abs(jaw(q)-jaw(qg))*1000
                        per_pixel=np.abs(frames[i,j,-1].astype('i2')-im.astype('i2')).mean(-1);pix=float(per_pixel.mean())
                        row['arms'][arm]=dict(ee_mm=float(ee[-1]),jaw_mm=float(grip[-1]),hit=bool(ee[-1]<=5 and grip[-1]<=5),
                                tight=bool(ee[-1]<=3 and grip[-1]<=3),loose=bool(ee[-1]<=8 and grip[-1]<=8),rgb_mae=pix,
                                moving_pixel_mae=float(per_pixel[changed].mean()) if changed.any() else None,
                                language_task_completed=bool(done[i,j].any()),action_ids=actions[i,j].tolist(),
                                correct_first=bool(actions[i,j,0]==case['goal_sequences'][goal][0]),
                                exact_sequence=bool(np.array_equal(actions[i,j],case['goal_sequences'][goal])))
                        rv[arm]=dict(frames=[publish(v) for v in frames[i,j]],ee=[round(d0,1)]+ee.round(1).tolist(),jaw=[round(j0,1)]+grip.round(1).tolist(),
                                     commands=actions[i,j].tolist(),hit=row['arms'][arm]['hit'])
                    visuals[goal]=dict(target=publish(im),reference=case['goal_sequences'][goal],arms=rv);case_rows.append(row)
                cached=dict(bytes=file.stat().st_size,sha=sha(file),task_name=task,rows=case_rows,prefix=prefix,receipt=receipt)
                save(cache_file,cached);js.write_text('window.servoCase='+json.dumps(dict(images=store,goals=visuals,task=task))+';')
        rows.extend(cached['rows']);audits.append(cached['prefix']);cases.append({**case,'language':cached['task_name']})
        extra=additional/(name+'.npz')
        if extra.is_file():
            with np.load(extra) as f,np.load(file) as base:
                if not (np.array_equal(f['start_receipt'],base['start_receipt']) and np.array_equal(f['goal_q'],base['goal_q']) and np.array_equal(f['goal_rgb'],base['goal_rgb'])):
                    raise ValueError('Crossed penalty arms have different native reference '+name)
                q=f['q'][:,:,-1];gq=f['goal_q'][:,-1,None];err=np.linalg.norm(q[:,:,:3]-gq[:,:,:3],axis=-1)*1000;jerr=np.abs(jaw(q)-jaw(gq))*1000
                for i,g in enumerate(FAMILIES):secondary[(name,g)]={arm:dict(hit=bool(err[i,j]<=5 and jerr[i,j]<=5),ee_mm=float(err[i,j]),jaw_mm=float(jerr[i,j])) for j,arm in enumerate(('raw_euclidean_zero','raw_metric_intermediate'))}
    if errors:raise ValueError('Missing registered case files: '+str(errors))
    if not rows:return
    groups=dict(all=rows,initial=[r for r in rows if r['panel']=='initial'],replication=[r for r in rows if r['panel']=='replication'],
                nontrivial=[r for r in rows if not r['initial_hit']],trivial=[r for r in rows if r['initial_hit']],
                libero90=[r for r in rows if r['suite']=='90'],libero10=[r for r in rows if r['suite']=='10'],
                omitted90=[r for r in rows if r['earlier_72_task_ids'] is False])
    groups.update({g:[r for r in rows if r['goal']==g] for g in FAMILIES})
    summary={};paired={}
    pairs=[('raw_metric','raw_euclidean'),('straight_metric','straight_euclidean'),('raw_metric','raw_direct'),('straight_metric','straight_direct'),('raw_metric','raw_openloop'),('raw_metric','raw_shuffled'),('straight_metric','raw_metric'),('raw_direct','hold'),('raw_metric','hold')]
    # Generate an identical cluster bootstrap for every arm and contrast within each cohort.
    for g,rs in groups.items():
        if not rs:continue
        ds=defaultdict(list)
        for idx,r in enumerate(rs):ds[(r['suite'],r['task'])].append(idx)
        ix=list(ds.values());Z=np.random.default_rng(482819).integers(0,len(ix),(20000,len(ix)))
        def stat(values):
            v=np.array(values);m=np.array([v[j].mean()for j in ix]);return dict(mean=float(m.mean()),sum=float(v.sum()),task95=np.quantile(m[Z].mean(1),[.025,.975]).tolist(),n=len(v),tasks=len(ix))
        summary[g]={arm:{metric:stat([r['arms'][arm][metric] for r in rs]) for metric in ('hit','ee_mm','jaw_mm','tight','loose','rgb_mae','correct_first','exact_sequence')} for arm in ARMS}
        paired[g]={a+'_minus_'+b: {metric:stat([float(r['arms'][a][metric])-float(r['arms'][b][metric]) for r in rs]) for metric in ('hit','ee_mm','jaw_mm','rgb_mae')} for a,b in pairs}
    pen={}
    if secondary:
        rr=[r for r in rows if (r['case'],r['goal']) in secondary];args=[('raw_metric','raw_euclidean_zero'),('raw_metric_intermediate','raw_euclidean')]
        for a,b in args:
            collect=lambda r,n:{**r['arms'], **secondary[(r['case'],r['goal'])]}[n]
            pen[a+' minus '+b]={k:clustered([float(collect(r,a)[k])-float(collect(r,b)[k]) for r in rr],rr) for k in ('hit','ee_mm','jaw_mm')}
    if len(secondary)==len(spec['cases'])*len(FAMILIES):
        contrast={k:clustered([float(secondary[(r['case'],r['goal'])]['raw_metric_intermediate'][k])-float(r['arms']['raw_direct'][k]) for r in rows],rows)
                  for k in ('hit','ee_mm','jaw_mm')}
        save(root/'crossed_metric_vs_direct.json',dict(scope='Retrospective comparison of the prospectively measured calibrated .03 planner and prespecified raw direct controller, on their exact same original physical starts and goals. The two planning penalties were crossed in advance. This specific direct comparison was not registered or used for policy selection.',calibrated_intermediate_minus_direct=contrast))
    audit=np.asarray(audits);receipt=dict(case_count=len(cases),case_expected=len(spec['cases']),requests=len(rows),native_controller_trajectories=len(rows)*len(ARMS),reference_trajectories=len(rows),
                  trivial_at_start=int(sum(r['initial_hit'] for r in rows)),within_case_shared_prefixes=int(audit[:,0].sum()),nonidentical_shared_prefixes=int(audit[:,1].sum()),
                  maximum_shared_q_diff=float(audit[:,2].max()),maximum_shared_pixel_diff=int(audit[:,3].max()),
                  oracle_exact_every_case=True,distinct_initial_receipts=len({tuple(json.loads((casefiles/(c['key']+'.json')).read_text())['receipt']) for c in cases}),
                  mismatch_logs=[p.name for p in sorted((root/'mismatches').glob('*.txt'))],runtime_lock=sha(root/'launch.json'),packet_sha={c['key']:json.loads((casefiles/(c['key']+'.json')).read_text())['sha'] for c in cases})
    save(root/'scores.json',dict(native=audit.tolist(),audit=receipt,arms=summary,paired=paired,crossed_path_cost=pen));save(root/'physical_rows.json',rows)
    from viewer import render
    render(root,cases,receipt,summary,paired,pen)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--partial',action='store_true');a=p.parse_args();main(a.root,a.partial)
