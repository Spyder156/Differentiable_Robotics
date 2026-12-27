"""Reconstruct native motor choices and display their actual source visual tangent."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from closed_reach import Camera,Servo
from offgrid_stream import receive,send


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def register(out):
    protocol=json.loads((out/'protocol.json').read_text())
    lock=dict(preregistered='Registered during blinded native data collection, after confirming the selector reproduces every original 16-way candidate cost. No new four-update efficacy score had been opened.',
        plans=sha(out/'protocol.json'),source=sha(Path(__file__)),cases=[c['key'] for c in protocol['cases']],goals='All 176 goals, both physically executed feedback trajectories and all four decisions.',
        objective='Replay the same FP32 network on exact recorded pixels at singleton batch size. Verify every physical command. Project true desired embedding displacement on the span of the two locally predicted source cardinal effects, report retained squared length, source-predicted vs observed movement cosine, and actual movement to goal. This is mechanism characterization without new fitting. The local two-dimensional drawing is not a global PCA or direct physical coordinate frame.',
        training='Original immutable 240-state source bank, K16. Each local display may use only the original camera observations and an already issued native action; the next observed image contributes only to measuring how well the predicted movement occurred.')
    f=out/'geometry_protocol.json';txt=json.dumps(lock,indent=2)
    if f.exists():assert f.read_text()==txt
    else:f.write_text(txt)


def worker(code):
    camera=Camera(code/'offgrid_stream.py',code/'geometry_camera.log')
    send(sys.stdout.buffer,json.dumps(camera.meta).encode())
    try:
        while blob:=receive(sys.stdin.buffer):
            with np.load(io.BytesIO(blob)) as f:imgs=f['rgb']
            rows=[camera(im) for im in imgs];mem=io.BytesIO()
            np.savez(mem,**{name:np.stack([r[name].astype('float16') for r in rows]) for name in rows[0]})
            send(sys.stdout.buffer,mem.getvalue())
    finally:camera.close()


def capture(out):
    assert (out/'geometry_protocol.json').is_file()
    geo=out/'geometry';geo.mkdir(exist_ok=True);remote='/dev/shm/dec28_closed_reach'
    node=['ssh','-o','BatchMode=yes','-i',str(Path.home()/'.runpod/ssh/runpodctl-ssh-key'),'-p','28201','root@213.173.110.156']
    with Path(__file__).open('rb') as f:subprocess.run(node+[f'cat > {remote}/closed_reach_geometry.py'],stdin=f,check=True)
    cmd=f'cd {remote} && env USE_HUB_KERNELS=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH={remote} python -u closed_reach_geometry.py worker {remote}'
    plan=json.loads((out/'protocol.json').read_text())
    with (geo/'remote.log').open('a') as log:
        proc=subprocess.Popen(node+[cmd],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log)
        try:
            meta=json.loads(receive(proc.stdout))
            for c in plan['cases']:
                for g in range(4):
                    name=c['key']+f'_g{g}.npz';dst=geo/name
                    if dst.exists():continue
                    with np.load(out/'scenes'/name) as f:
                        assert meta==json.loads(str(f['camera']))
                        rgb=np.concatenate([f['rgb_start'][None],f['rgb_target'][None],f['rgb'][:2].reshape(8,224,224,3)])
                    mem=io.BytesIO();np.savez_compressed(mem,rgb=rgb);send(proc.stdin,mem.getvalue());blob=receive(proc.stdout)
                    if blob is None:raise RuntimeError('Camera stopped')
                    with np.load(io.BytesIO(blob)) as f:assert all(f[k].shape==(10,544) for k in ('dino','inertia'))
                    tmp=dst.with_suffix('.part');tmp.write_bytes(blob);tmp.replace(dst)
        finally:proc.stdin.close();proc.wait(timeout=45)
    (geo/'features.json').write_text(json.dumps(dict(files={p.name:sha(p) for p in sorted(geo.glob('*.npz'))},camera=meta),indent=2))


def cos(x,y):
    d=np.linalg.norm(x)*np.linalg.norm(y)
    return float(np.dot(x,y)/d) if d>1e-15 else None


def analyze(out):
    proto=json.loads((out/'protocol.json').read_text());xy=np.array(proto['commands_xy'])/.18;geo=out/'geometry';records=[];series={}
    with np.load(out/'bank.npz') as b:
        worlds={enc:Servo(b[enc+'_starts'],b[enc+'_effects'],proto['commands_xy']) for enc in ('dino','inertia')}
    for c in proto['cases']:
        for g in range(4):
            key=c['key']+f'_g{g}';series[key]={}
            with np.load(out/'scenes'/(key+'.npz')) as f:issued=f['choices'][:2]
            with np.load(geo/(key+'.npz')) as f:
                for arm,enc in enumerate(('dino','inertia')):
                    vectors=f[enc].astype(np.float64);world=worlds[enc];goal=vectors[1];history=np.stack([vectors[0],*vectors[2+4*arm:6+4*arm]])
                    stages=[]
                    for t in range(4):
                        now,nxt=history[t:t+2];p=world.predicted(now);selected=world.choose(now,goal,p)
                        if selected!=issued[arm,t]:raise ValueError(f'Selector disagreement on {key} {t} {enc}')
                        J=np.linalg.lstsq(xy[1:],p[1:]-p[0],rcond=None)[0]
                        # Choose positive x first, positive orthogonal y second.
                        ex=J[0]/np.linalg.norm(J[0]);ey=J[1]-np.dot(J[1],ex)*ex;ey/=np.linalg.norm(ey);B=np.stack([ex,ey],axis=1)
                        target=goal-now-p[0];actual=nxt-now-p[0];pred=p-p[0]
                        tt=target@B;aa=actual@B;pp=pred@B
                        fraction=float(np.dot(tt,tt)/max(1e-12,np.dot(target,target)))
                        rec=dict(task=c['suite']+'_'+str(c['task']),key=key,encoder=enc,stage=t,selected=selected,
                            explained=fraction,command_cosine=cos(nxt-now,p[selected]),goal_cosine=cos(nxt-now,goal-now),
                            remaining_visual_ratio=float(np.linalg.norm(goal-nxt)/max(1e-8,np.linalg.norm(goal-now))))
                        records.append(rec);stages.append(dict(target=tt.round(5).tolist(),actual=aa.round(5).tolist(),candidates=pp.round(5).tolist(),selected=selected,explained=round(fraction,5),cosine=rec['command_cosine']))
                    series[key][enc]=stages
    assert len(records)==1408
    summary={}
    for enc in ('dino','inertia'):
        rows=[r for r in records if r['encoder']==enc];summary[enc]={}
        for field in ('explained','command_cosine','goal_cosine','remaining_visual_ratio'):
            vals=[np.mean([r[field] for r in rows if r['task']==task and r[field] is not None]) for task in sorted({r['task'] for r in rows})]
            draws=np.random.default_rng(594821).integers(len(vals),size=(10000,len(vals)))
            summary[enc][field]=dict(mean=float(np.mean(vals)),interval=np.quantile(np.array(vals)[draws].mean(1),[.025,.975]).tolist(),tasks=vals)
    (geo/'summary.json').write_text(json.dumps(dict(decisions=len(records),selector_mismatches=0,summary=summary,protocol=sha(out/'geometry_protocol.json'),features=sha(geo/'features.json')),indent=2))
    (geo/'decisions.json').write_text(json.dumps(records,separators=(',',':'),allow_nan=False))
    (geo/'display.json').write_text(json.dumps(series,separators=(',',':'),allow_nan=False))
    print({e:{k:round(v['mean'],3) for k,v in row.items()} for e,row in summary.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['register','worker','capture','analyze']);p.add_argument('root',type=Path);a=p.parse_args()
    dict(register=register,worker=worker,capture=capture,analyze=analyze)[a.mode](a.root)

