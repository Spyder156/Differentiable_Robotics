"""Measure the trained visual bends on identical reference motions before comparing control."""
import argparse
import io
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from offgrid_stream import send,receive


def angles(z):
    values={}
    for label,stream in [('global',z[:,0]),('patches',z[:,1:]),('all',z)]:
        v=np.diff(stream.reshape(5,-1).astype(np.float64),axis=0)
        norms=np.linalg.norm(v,axis=1)
        cos=np.sum(v[1:]*v[:-1],axis=1)/(norms[1:]*norms[:-1]).clip(1e-12)
        a=np.degrees(np.arccos(cos.clip(-1,1))).tolist()
        values[label]=[angle if norms[j]>1e-8 and norms[j+1]>1e-8 else None for j,angle in enumerate(a)]
    return values


def worker(folder):
    import torch
    from straight_model import VisualEncoder
    torch.set_num_threads(1);models={};plan=json.loads((folder/'protocol.json').read_text())
    import hashlib
    for name,checksum in plan['weights'].items():
        p=folder/name;assert hashlib.sha256(p.read_bytes()).hexdigest()==checksum
        ck=torch.load(p,map_location='cpu',weights_only=True);m=VisualEncoder(False).eval()
        m.load_state_dict(ck['encoder']);models[name.removeprefix('small_').removesuffix('.pt')]=m
    with (folder/'bends_camera.log').open('a') as log:
        cam=subprocess.Popen([sys.executable,'-u',str(folder/'offgrid_stream.py'),'worker'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log)
        try:
            meta=json.loads(receive(cam.stdout));assert meta==plan['camera_runtime']
            send(sys.stdout.buffer,json.dumps(meta).encode())
            while blob:=receive(sys.stdin.buffer):
                with np.load(io.BytesIO(blob)) as f:rgb=f['rgb']
                buf=io.BytesIO();np.savez(buf,rgb=rgb);send(cam.stdin,buf.getvalue())
                with np.load(io.BytesIO(receive(cam.stdout))) as f:
                    dino=f['dino'].reshape(5,17,32).astype(np.float32);inertia=f['inertia'].reshape(5,17,32)
                result=dict(dino=angles(dino),inertia=angles(inertia));x=torch.from_numpy(dino)
                with torch.inference_mode():
                    for name,net in models.items():result[name]=angles(net(x).numpy())
                send(sys.stdout.buffer,json.dumps(result,allow_nan=False).encode())
        finally:cam.stdin.close();cam.wait(timeout=45)


def study(root,host,port,key):
    from confirm_reach_report import cluster_weights,estimator,write,sha
    folder=root/'paired_camera';plan=json.loads((folder/'protocol.json').read_text())
    spec=dict(panel=sha(folder/'protocol.json'),signals='For each original confirmed reference, capture start and four decision endpoints. The issued commands are A,A,B,B; compare the first and third observed visual angles (same commanded direction) with the second (command switches). Use all 544 motor input coordinates as the main readout; also separate global vs spatial cells. Exclude zero displacements from angles and report their number. Three paired compact encoder fit seeds per goal. No selections by native policy performance. Intervals resample task IDs, conditional on the source fits.')
    lock=folder/'bends_protocol.json'
    if lock.exists() and json.loads(lock.read_text())!=spec:raise ValueError('Changed geometry protocol')
    write(lock,spec)
    remote='/dev/shm/dec28_paired_camera';cmd=['ssh','-o','BatchMode=yes','-o','ServerAliveInterval=30','-p',str(port),'-i',key,host]
    with Path(__file__).open('rb') as src:subprocess.run(cmd+[f'cat > {remote}/paired_camera_bends.py'],stdin=src,check=True)
    worker_cmd=f'cd {remote} && env USE_HUB_KERNELS=0 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -u paired_camera_bends.py worker {remote}'
    proc=subprocess.Popen(cmd+[worker_cmd],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    rows=[]
    try:
        assert json.loads(receive(proc.stdout))==plan['camera_runtime']
        for case in plan['cases']:
            for g,ref in enumerate(case['goals']):
                assert ref[0]==ref[1] and ref[2]==ref[3] and ref[1]!=ref[2]
                name=case['key']+f'_g{g}'
                with np.load(root/'confirm_reach/scenes'/(name+'.npz')) as f:
                    rgb=np.concatenate([f['rgb_start'][None],f['reference_images']])
                payload=io.BytesIO();np.savez_compressed(payload,rgb=rgb);send(proc.stdin,payload.getvalue())
                rows.append(dict(key=name,task=case['task'],models=json.loads(receive(proc.stdout))))
    finally:
        proc.stdin.close()
        if proc.wait(timeout=60):raise RuntimeError('Geometry worker exited unsuccessfully')
    summary={};groups=cluster_weights([r['task'] for r in rows])[0]
    for space in ('all','global','patches'):
        arrays={};counts={}
        for net in ('prediction','straight','dino','inertia'):
            ids=[net] if net in ('dino','inertia') else [f'{net}_{s}' for s in (11,22,33)]
            a=np.array([[ [r['models'][m][space][j] for j in (0,1,2)] for m in ids] for r in rows],float)
            counts[net]=int(np.isnan(a).sum())
            with np.errstate(invalid='ignore'):
                a=np.nanmean(a,axis=1)
            arrays[net]=np.stack([np.nanmean(a[:,[0,2]],1),a[:,1]],axis=1)
        means={k:np.nanmean(v,0).tolist() for k,v in arrays.items()}
        delta=arrays['straight']-arrays['prediction'];valid=np.isfinite(delta).all(1)
        summary[space]=dict(same_command_then_switch_means=means,undefined_angle_counts=counts,
             paired_complete_requests=int(valid.sum()),straight_minus_prediction=np.mean(delta[valid],0).tolist(),
             intervals=estimator(delta[valid],groups[:,valid]))
    write(folder/'bends.json',dict(scope=spec,requests=len(rows),summary=summary,rows=rows))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['study','worker']);p.add_argument('root',type=Path)
    p.add_argument('--host');p.add_argument('--port',type=int);p.add_argument('--key');a=p.parse_args()
    if a.mode=='study':study(a.root,a.host,a.port,a.key)
    else:worker(a.root)
