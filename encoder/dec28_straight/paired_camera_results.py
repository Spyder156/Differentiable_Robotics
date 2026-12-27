"""Recompute each camera outcome and require replica DINO parity with the previous study."""
import argparse
import base64
import csv
from hashlib import sha256
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from confirm_reach_report import cluster_weights,estimator,write


ARMS=('prediction','straight','dino','inertia')


def jpg(frame):
    im=Image.fromarray(frame).resize((160,160),Image.Resampling.LANCZOS)
    buf=io.BytesIO();im.save(buf,format='JPEG',quality=82)
    return 'data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode()


def reconstruct(root,case,goal,save_gallery):
    key=f"{case['key']}_g{goal}"
    name=key+'.npz';path=root/'paired_camera/scenes'/name
    with np.load(path,allow_pickle=False) as current,np.load(root/'confirm_reach/scenes'/name,allow_pickle=False) as previous:
        assert current['arms'].tolist()==['prediction','straight','dino','replay'] and int(current['seed'])==case['seed']
        assert current['fork'].tolist()==[str(previous['initial']),str(previous['fork'])]
        assert np.array_equal(current['rgb_start'],previous['rgb_start']) and np.array_equal(current['q_start'],previous['q_start'])
        assert np.array_equal(current['rgb_goal'],previous['rgb_target']) and np.array_equal(current['reference_q'],previous['reference_q'])
        q=current['q'];rgb=current['rgb'];choices=current['choices']
        for i,j in [(2,0),(3,2)]:
            assert np.array_equal(q[i],previous['q'][j]) and np.array_equal(rgb[i],previous['rgb'][j]) and np.array_equal(choices[i],previous['choices'][j]),(key,i,j)
        traces=np.concatenate([q[:3],previous['q'][1:2]])
        target=previous['reference_q'][-1,:3].astype(float)
        errors=np.linalg.norm(traces[:,7::8,:3].astype(float)-target,axis=-1)*1000
        gap=errors[1,-1]-errors[0,-1]
        row=dict(key=key,task=case['task'],seed=case['seed'],goal=goal,straight_minus_prediction_mm=gap,
                 **{k:float(errors[j,-1]) for j,k in enumerate(ARMS)})
        if save_gallery:
            frames=np.concatenate([rgb[:3],previous['rgb'][1:2]])
            content=dict(key=key,start=jpg(current['rgb_start']),target=jpg(current['rgb_goal']),
                         arms={k:dict(frames=[jpg(frame) for frame in frames[i]],mm=errors[i].round(2).tolist()) for i,k in enumerate(ARMS)})
            (root/'paired_camera/cases'/(key+'.js')).write_text('window.cameraTrial='+json.dumps(content,separators=(',',':'))+';')
    return row,sha256(path.read_bytes()).hexdigest()


def report(root):
    out=root/'paired_camera';plan=json.loads((out/'protocol.json').read_text())
    old=root/'confirm_reach';assert sha256((old/'protocol.json').read_bytes()).hexdigest()==plan['original_protocol']
    assert sha256((old/'results.json').read_bytes()).hexdigest()==plan['original_results']
    (out/'cases').mkdir(exist_ok=True);rows=[];files={}
    for case in plan['cases']:
        for goal in range(2):
            row,digest=reconstruct(root,case,goal,True);files[row['key']]=digest;rows.append(row)
    assert len(rows)==len(files)==156 and len({r['task'] for r in rows})==78
    def summarize(part):
        errors={k:np.array([r[k] for r in part]) for k in ARMS}
        weights,_,_,_=cluster_weights([r['task'] for r in part])
        error=errors['straight']-errors['prediction']
        hits=(errors['straight']<=10).astype(float)-(errors['prediction']<=10)
        return dict(arms={k:dict(mm=float(e.mean()),hit10=int((e<=10).sum()),hit3=int((e<=3).sum()),n=len(e)) for k,e in errors.items()},
             straight_minus_prediction=dict(mm=float(error.mean()),mm95=estimator(error,weights),
                        hit10=float(hits.mean()),hit95=estimator(hits,weights),
                        straight_only=int((hits>0).sum()),prediction_only=int((hits<0).sum())))
    stats=summarize(rows);by_seed={s:summarize([r for r in rows if r['seed']==s]) for s in (11,22,33)}
    prior=json.loads((old/'results.json').read_text())
    for k in ('dino','inertia'):
        assert np.isclose(stats['arms'][k]['mm'],prior['summary'][k]['final']['mean'])
    with (out/'goals.csv').open('w',newline='') as fh:
        w=csv.DictWriter(fh,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    lock=dict(files=files,protocol=sha256((out/'protocol.json').read_bytes()).hexdigest(),
              dino_full_trajectory_exact=156,reference_full_trajectory_exact=156,actual_new_policy_trajectories=312)
    write(out/'verification.json',lock)
    desc=dict(all=stats,by_seed=by_seed,task_ids=78,goals=156,protocol=lock['protocol'])
    write(out/'summary.json',desc)
    template=Path(__file__).with_name('paired_camera_viewer.html').read_text()
    template=template.replace('{{DATA}}',json.dumps(dict(keys=[r['key'] for r in rows],results=desc)))
    (out/'index.html').write_text(template)
    print(stats,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    report(p.parse_args().root.resolve())
