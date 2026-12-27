"""Verify every paired fit seed on the same 156 images and compare their endpoints."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from confirm_reach_report import cluster_weights,estimator,write
from paired_camera_results import jpg


def report(root):
    parent=root/'paired_camera';out=parent/'cross'
    protocol=json.loads((out/'protocol.json').read_text())
    assert sha256((parent/'protocol.json').read_bytes()).hexdigest()==protocol['balanced_protocol']
    base=json.loads((parent/'verification.json').read_text())
    original=json.loads((root/'confirm_reach/native_lock.json').read_text())['files']
    bends={r['key']:r['models'] for r in json.loads((parent/'bends.json').read_text())['rows']}
    rows=[];files={};paired_sequences=0
    for case in protocol['cases']:
        for goal in range(2):
            key=f"{case['key']}_g{goal}";name=key+'.npz';p=out/'scenes'/name
            prior=parent/'scenes'/name;old=root/'confirm_reach/scenes'/name
            assert sha256(prior.read_bytes()).hexdigest()==base['files'][key]
            assert sha256(old.read_bytes()).hexdigest()==original[name]
            files[key]=sha256(p.read_bytes()).hexdigest()
            with np.load(p) as f,np.load(prior) as a,np.load(old) as o:
                assert np.array_equal(f['fork'],a['fork']) and np.array_equal(f['reference_q'],o['reference_q'])
                assert np.array_equal(f['rgb_goal'],o['rgb_target']) and np.array_equal(f['rgb_start'],o['rgb_start'])
                q=f['q'];rgb=f['rgb'];seq=f['choices']
                for i,j in [(-2,0),(-1,2)]:
                    assert np.array_equal(q[i],o['q'][j]) and np.array_equal(rgb[i],o['rgb'][j]) and np.array_equal(seq[i],o['choices'][j])
                names=f['arms'].tolist();seed=case['seed'];gallery=parent/'cases'/(key+'.js')
                content=json.loads(gallery.read_text().removeprefix('window.cameraTrial=').removesuffix(';'))
                content.update(seed=seed,extra={})
                content['reference']=[jpg(im) for im in o['reference_images'][:3]]
                content['angles']={k:v['all'] for k,v in bends[key].items()}
                positions=np.vstack([o['q_start'][:3],o['reference_q'][7::8,:3]]).astype(float)
                velocity=np.diff(positions,axis=0);speed=np.linalg.norm(velocity,axis=1)
                cos=np.sum(velocity[:-1]*velocity[1:],axis=1)/(speed[:-1]*speed[1:]).clip(1e-16)
                content['angles']['hand']=[float(x) if a>1e-8 and b>1e-8 else None for x,a,b in zip(np.degrees(np.arccos(cos.clip(-1,1))),speed[:-1],speed[1:])]
                target=o['reference_q'][-1,:3].astype(float)
                baseline=np.linalg.norm(o['q'][:2,-1,:3].astype(float)-target,axis=1)*1000
                for s in (11,22,33):
                    record=dict(key=key,task=case['task'],goal=goal,seed=s,dino=float(baseline[0]),inertia=float(baseline[1]))
                    if s==seed:
                        qs=a['q'][:2];commands=a['choices'][:2];ims=None
                    else:
                        idx=[names.index(m+'_'+str(s)) for m in ('prediction','straight')]
                        qs=q[idx];commands=seq[idx];ims=rgb[idx];content['extra'][str(s)]={}
                    error=np.linalg.norm(qs[:,7::8,:3].astype(float)-target,axis=2)*1000
                    for j,method in enumerate(('prediction','straight')):
                        record[method]=float(error[j,-1])
                        if ims is not None:
                            content['extra'][str(s)][method]=dict(frames=[jpg(im) for im in ims[j]],mm=error[j].round(2).tolist())
                    record['commands_differ']=int(not np.array_equal(commands[0],commands[1]))
                    paired_sequences+=record['commands_differ'];rows.append(record)
                tmp=gallery.with_suffix('.part');tmp.write_text('window.cameraTrial='+json.dumps(content,separators=(',',':'))+';');tmp.replace(gallery)
    assert len(rows)==468 and len(files)==156
    def stats(subset):
        tasks=[r['task'] for r in subset];weights,_,_,_=cluster_weights(tasks)
        arrays={m:np.array([r[m] for r in subset]) for m in ('prediction','straight')}
        diff=arrays['straight']-arrays['prediction']
        hit=(arrays['straight']<=10).astype(float)-(arrays['prediction']<=10)
        references={}
        for ref in ('dino','inertia'):
            baseline=np.array([r[ref] for r in subset])
            for name,v in arrays.items():
                gap=v-baseline
                references[f'{name}_minus_{ref}']=dict(mm=float(gap.mean()),mm95=estimator(gap,weights))
        return dict(arms={k:dict(mm=float(v.mean()),within10=int((v<=10).sum()),n=len(v)) for k,v in arrays.items()},
            paired_reference_comparisons=references,
            paired_mm=float(diff.mean()),task_interval_mm=estimator(diff,weights),
            paired_hits=float(hit.mean()),task_interval_hits=estimator(hit,weights),
            straight_only=int((hit>0).sum()),prediction_only=int((hit<0).sum()))
    pooled=stats(rows);seeds={s:stats([r for r in rows if r['seed']==s]) for s in (11,22,33)}
    with (out/'goals.csv').open('w',newline='') as fh:
        w=csv.DictWriter(fh,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    write(out/'summary.json',dict(all=pooled,by_seed=seeds,paired_command_sequences_differ=paired_sequences,
         scope='The same 156 physical requests across all three seeds. The task interval is conditional on these three fits.'))
    write(out/'verification.json',dict(files=files,original_dino_exact=156,original_reference_exact=156,
         balanced_native_verified=156,new_learned_rollouts=624,learned_rollouts_across_both_panels=936))
    template=Path(__file__).with_name('paired_camera_viewer.html').read_text()
    keys=[c['key']+f'_g{i}' for c in protocol['cases'] for i in range(2)]
    data=dict(keys=keys,results=json.loads((parent/'summary.json').read_text()),cross=pooled,by_seed=seeds)
    (parent/'index.html').write_text(template.replace('{{DATA}}',json.dumps(data)))
    (out/'complete').write_text(sha256((out/'verification.json').read_bytes()).hexdigest()+'\n')
    print(pooled,seeds,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    report(p.parse_args().root.resolve())
