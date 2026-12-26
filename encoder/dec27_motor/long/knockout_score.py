"""Audit physical reset and policy identities against the original immutable long-run recordings."""
import base64
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from pathlib import Path
import sys
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np
from PIL import Image


def digest(p):return sha256(p.read_bytes()).hexdigest()


def film(a):
    frames=a['rgb'][np.linspace(0,len(a['rgb'])-1,5).astype(int)]
    im=Image.fromarray(np.concatenate(frames,axis=1));b=BytesIO();im.save(b,format='WEBP',quality=80)
    return base64.b64encode(b.getvalue()).decode()


def run(root,source):
    original=json.loads((source/'native-checksums.json').read_text());out={};ledger={};rows=[];cards=''
    if len(list((root/'rows').glob('*.npz')))!=32:return
    for mode,spacing in [('fixed10',10),('ensemble',1)]:
        d=[];ok=[];ko=[];first=[];rt=[];rz=[]
        for suite,task in product(('object','spatial'),(0,4)):
            for init,seed in product((7,36),(11,22)):
                key=f'{seed}_{suite}_{task}_{init}.npz'
                f=source/'rows'/f'long_hybrid_{mode}_{key}';z=root/'rows'/f'zero_{mode}_{key}'
                if digest(f)!=original[f.name]:raise ValueError('Original source trace drift')
                ledger[z.name]=digest(z)
                with np.load(f) as a,np.load(z) as b:
                    for field in ('suite','task','init','seed','start_digest','camera_digest','model_sha256'):
                        if not np.array_equal(a[field],b[field]):raise ValueError('Mismatch '+field)
                    if not all(np.array_equal(a[k][0],b[k][0]) for k in ('q','rgb')):raise ValueError('Different captured initial observation')
                    for t in (a,b):
                        n=int(t['steps'])
                        if not np.array_equal(t['calls'],np.arange(0,n,spacing)) or t['actions'].shape!=(n,7) or not np.isfinite(t['actions']).all() or t['times'][-1]!=n:raise ValueError('Incorrect native budget or missing last action')
                    l=int(a['success']);r=int(b['success']);d.append(l-r);ok.append(l);ko.append(r);rt.append([len(a['calls']),len(a['actions'])]);rz.append([len(b['calls']),len(b['actions'])])
                    diff=float(np.linalg.norm(a['actions'][0,:3]-b['actions'][0,:3]));first.append(diff)
                    rows.append(dict(suite=suite,task=task,init=init,seed=seed,clock=mode,normal=l,zero=r,first_translation_difference=diff,normal_trace_sha256=original[f.name],zero_trace_sha256=ledger[z.name]))
                    if seed==11:
                        cards+=f'<details><summary>{mode} · {suite} task {task} · state {init}</summary>'
                        for title,v in [('Normal destination',a),('Zero destination',b)]:
                            cards+=f'<p>{title} · {int(v["steps"])} controls · {"success" if bool(v["success"]) else "failure"}</p><img alt="Five genuine simulator frames" src="data:image/webp;base64,{film(v)}">'
                        cards+='</details>'
        x=np.array(d).reshape(4,2,2);g=np.random.default_rng(122727);boot=[]
        for _ in range(4000):
            ti=np.r_[g.integers(2,size=2),g.integers(2,4,size=2)];boot.append(x[ti[:,None,None],g.integers(2,size=(4,2,1)),g.integers(2,size=(1,1,2))].mean())
        task_sum=x.sum((1,2))
        out[mode]=dict(normal=sum(ok),zero=sum(ko),normal_by_seed=np.array(ok).reshape(-1,2).sum(0).tolist(),zero_by_seed=np.array(ko).reshape(-1,2).sum(0).tolist(),wins=int((x>0).sum()),losses=int((x<0).sum()),ties=int((x==0).sum()),effect=float(x.mean()),bootstrap95=np.quantile(boot,[.025,.975]).tolist(),exact_task_flip_p=np.mean([abs(np.dot(task_sum,v))>=abs(task_sum.sum()) for v in product((-1,1),repeat=4)]),median_initial_translation_delta=float(np.median(first)),normal_calls_steps=np.sum(rt,0).tolist(),zero_calls_steps=np.sum(rz,0).tolist())
    pack=dict(arms=out,physical_starts=8,training_seeds=[11,22],registered_pairs=32,all_reset_camera_state_checkpoint_matches=True,records=rows);(root/'results.json').write_text(json.dumps(pack,indent=2))
    table=''.join(f'<tr><td>{k}</td><td>{v["normal"]}/16</td><td>{v["zero"]}/16</td><td>{v["wins"]} / {v["losses"]}</td><td>{100*v["effect"]:+.1f}</td><td>{v["exact_task_flip_p"]:.3g}</td></tr>' for k,v in out.items())
    (root/'index.html').write_text('<!doctype html><meta charset=utf-8><title>Does the trained hybrid use its destination?</title><style>body{font:16px/1.55 system-ui;max-width:950px;margin:45px auto;padding:0 20px}td,th{padding:6px;text-align:left}img{width:100%}summary{padding:6px;cursor:pointer}</style><h1>Does the trained hybrid use its destination?</h1><p>The 9,000-update hybrid received the same camera history, measured gripper, task and previous control. The intervention zeroed its predicted future displacement before decoding each 16-action proposal. Both seed-specific models, all eight real starts, and both native planning schedules passed exact initial state, observation and weight checks. Normal rollouts are the independently archived originals.</p><table><tr><th>Clock</th><th>Normal</th><th>Zero</th><th>Normal wins / losses</th><th>Difference, pp</th><th>Four-task exact p</th></tr>'+table+'</table><h2>Matched starts</h2><p>Five actual frames per arm, including both endpoints. The gallery consistently displays training seed 11.</p>'+cards)
    zipfile=root/'destination-knockout.zip'
    with ZipFile(zipfile,'w',ZIP_DEFLATED) as z:
        for name in ('results.json','index.html','code/KNOCKOUT.md'):z.write(root/name,name)
    with ZipFile(zipfile) as z:assert z.testzip() is None
    (root/'verified.json').write_text(json.dumps(dict(sha256=digest(zipfile),new_trajectories=len(rows),verified_originals=len(rows))));print(out,flush=True)


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
