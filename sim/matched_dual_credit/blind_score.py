"""Seal independent held-out fork decisions before opening the paired physical returns."""
import argparse
import hashlib
import io
import json
import os
import shlex
import subprocess
import sys
import tarfile
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from protocol import sha,write


def remote():
    import torch
    from model import DualActor
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    payload={}
    with tarfile.open(mode='r|',fileobj=sys.stdin.buffer) as tar:
        for item in tar:payload[item.name]=tar.extractfile(item).read()
    z=np.load(io.BytesIO(payload['observed.npz']));ids=z['id'].tolist()
    history=tuple(torch.as_tensor(z[k],dtype=torch.float32) for k in ('front','wrist','q','prev','language'))
    plan=torch.as_tensor(z['plan'],dtype=torch.float32);age=torch.as_tensor(z['age'])
    result={'ids':ids,'predictions':{},'observed':hashlib.sha256(payload['observed.npz']).hexdigest()}
    with torch.inference_mode():
        for m in ('turn','direct'):
            name='reward_fixed_'+m+'_11'
            meta=json.loads(payload[name+'.json'])
            for label,path in [('selected',name+'.pt'),('final100',name+'.final100.pt'),('initial','parent.pt')]:
                model=DualActor(m).eval();model.load_state_dict(torch.load(io.BytesIO(payload[path]),map_location='cpu',weights_only=True)['state'])
                if label=='initial':model.offset.fill_(meta['initial_offset'])
                scores=model.scores(history,plan,age).numpy()
                result['predictions'][m+'_'+label]={'now':(scores>0).astype(int).tolist(),'score':scores.tolist(),'weights':hashlib.sha256(payload[path]).hexdigest(),'offset':float(model.offset)}
    print(json.dumps(result))


def predict(root,models,dirname='blind_forks'):
    folder=root/dirname;proof=json.loads((folder/'acquisition.complete').read_text());assert proof['observed']==sha(folder/'observed.npz')
    primary=root/'primary/models';payload={'observed.npz':folder/'observed.npz','parent.pt':models/'fixed_11.pt'}
    for m in ('turn','direct'):
        tag='reward_fixed_'+m+'_11'
        for k in ['.pt','.final100.pt','.json']:payload[tag+k]=primary/(tag+k)
    packed=io.BytesIO()
    with tarfile.open(mode='w',fileobj=packed) as archive:
        for k,p in payload.items():archive.add(p,arcname=k,recursive=False)
    ssh=['ssh','-o','BatchMode=yes','-i',str(Path.home()/'.runpod/ssh/runpodctl-ssh-key'),'-p','28201']
    peer='root@213.173.110.156';dest='/tmp/aktok_matched_dual_credit'
    subprocess.run(['rsync','-rt','-e',shlex.join(ssh),__file__,peer+':'+dest+'/'],check=True)
    out=subprocess.run([*ssh,peer,f'cd {dest} && env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python blind_score.py --remote'],input=packed.getvalue(),stdout=subprocess.PIPE,check=True)
    choices=json.loads(out.stdout);assert choices['observed']==proof['observed']
    write(folder/'readout_choices.json',choices,True)
    lock=folder/'readout_lock.json'
    if not lock.is_file():write(lock,dict(choices=sha(folder/'readout_choices.json'),weights=sha(primary/'decision_lock.json'),at=datetime.now(timezone.utc).isoformat()),True)
    print(lock.read_text())


def outcomes(root,second_lock,dirname='blind_forks'):
    folder=root/dirname;assert sha(folder/'readout_choices.json')==json.loads((folder/'readout_lock.json').read_text())['choices']
    assert second_lock.is_file(), 'Independent clock-only encoder forecaster must seal first'
    proof=json.loads(second_lock.read_text()); assert proof['decisions_sha256']==sha(second_lock.with_name('decisions.json'))
    obs=json.loads((folder/'available.json').read_text());pred=json.loads((folder/'readout_choices.json').read_text());idx={k:i for i,k in enumerate(pred['ids'])}
    rows=[];goals={}
    for r in obs:
        i=r['id'];arms=[]
        for tag in ('now','wait'):
            with np.load(folder/'branches'/(i+'_'+tag+'.npz')) as f:arms.append(int(f['goal']))
        assert r['eligible'] or arms[0]==arms[1]
        goals[i]={'now':arms[0],'wait':arms[1]};choices={}
        for m,d in pred['predictions'].items():
            early=d['now'][idx[i]] if r['eligible'] else 0
            choices[m]=dict(now=bool(early),goal=arms[0] if early else arms[1])
        rows.append(dict(**r,goals=goals[i],choices=choices))
    result={}
    for name,g in [('all',rows),('familiar',[r for r in rows if r['suite']!='10']),('withheld_long',[r for r in rows if r['suite']=='10'])]:
        result[name]=dict(n=len(g),eligible=sum(r['eligible'] for r in g),now=sum(r['goals']['now'] for r in g),wait=sum(r['goals']['wait'] for r in g),
            now_only=sum(r['goals']['now']>r['goals']['wait'] for r in g),wait_only=sum(r['goals']['now']<r['goals']['wait'] for r in g),
            decisions={m:dict(early=sum(r['choices'][m]['now'] for r in g),solved=sum(r['choices'][m]['goal'] for r in g)) for m in pred['predictions']})
    write(folder/'outcomes.json',dict(readout_predictions=sha(folder/'readout_lock.json'),independent_predictions=sha(second_lock),goals=goals),True)
    write(folder/'scores.json',dict(groups=result,rows=rows),True);print(result)


if __name__=='__main__':
    if '--remote' in sys.argv:remote()
    else:
        p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--models',type=Path);p.add_argument('--release-after',type=Path);p.add_argument('--dirname',default='blind_forks');a=p.parse_args();outcomes(a.root,a.release_after,a.dirname) if a.release_after else predict(a.root,a.models,a.dirname)
