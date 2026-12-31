"""Independently replay original camera bytes into exactly the deployed pace-head feature vector."""
import hashlib
import io
import json
import struct
import subprocess
import sys
from pathlib import Path
import numpy as np
from register import ROOT,FORK,OLD,seal,sha

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'fair_motion_credit'))
from dispatch import SSH,INPUTS,command,pack

WORKER=r'''
import io,json,struct,sys
import numpy as np
import torch
from native import observe
from collect import WIRE
from care_observer import geometry
from pixel_model import PixelActor
from policy import input_vector
torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
def receive():
    n=struct.unpack('>Q',sys.stdin.buffer.read(8))[0]
    return io.BytesIO(sys.stdin.buffer.read(n))
clock=PixelActor('turn').cuda().eval()
clock.load_state_dict(torch.load(receive(),map_location='cpu',weights_only=True)['state'])
pack=np.load(receive());errors=[]
for i in range(len(pack['id'])):
    hist=[]
    for f,w,q,a in zip(pack['front'][i],pack['wrist'][i],pack['sensor_q'][i],pack['sensor_prev'][i]):
        hist.append((*observe(clock,f,w),torch.tensor(q,device='cuda'),torch.tensor(a,device='cuda')))
    age=int(pack['age'][i]);held=pack['held'][i]
    pose=geometry(clock,hist,torch.tensor(pack['language'][i],device='cuda')[None],held,age)
    x=input_vector(pose,pack['sensor_q'][i,-1],pack['sensor_prev'][i,-1],held,age)
    want=input_vector({k:pack[k][i]for k in ('mixed','axis','delta','signed','bend','margin')},pack['sensor_q'][i,-1],pack['sensor_prev'][i,-1],held,age)
    errors.append(dict(id=str(pack['id'][i]),dimensions=len(x),exact=bool(np.array_equal(x,want)),max_error=float(np.abs(x-want).max())))
WIRE.write((json.dumps(errors)+'\n').encode());WIRE.flush()
'''


def verify():
    with np.load(FORK/'early/18/compact.npz') as source:
        ids=sorted(source['id'].tolist())[:6]
    files=[FORK/'fit/branches'/(i+'_normal.npz')for i in ids]
    keys='front wrist sensor_q sensor_prev age language held mixed axis delta signed bend margin'.split()
    arrays={k:[]for k in keys}
    for p in files:
        with np.load(p)as z:
            for k in keys:arrays[k].append(z[k].copy())
    buf=io.BytesIO();np.savez_compressed(buf,id=ids,**arrays)
    weight=OLD/'fits/true_turn_11.pt';streams=[weight.read_bytes(),buf.getvalue()]
    wire=b''.join(struct.pack('>Q',len(s))+s for s in streams)
    d='/workspace/aktok/care_study/pacing/sentinel'
    command('mkdir -p /dev/shm/aktok_care_pacing/feature_check && tar -xf - -C /dev/shm/aktok_care_pacing/feature_check',input=pack({'replay.py':WORKER.encode()}))
    cmd=f'cd {d} && PYTHONPATH=$PWD:{INPUTS} PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python /dev/shm/aktok_care_pacing/feature_check/replay.py'
    proc=subprocess.run(SSH+[cmd],input=wire,capture_output=True,check=True);rows=json.loads(proc.stdout)
    seal(ROOT/'causal_feature_parity.json',dict(scope='Six immutable reached and strictly matched original training prefixes, no held-out states. Camera and gripper to active controller all 342 scalar inputs.',
         source_files={i:sha(p)for i,p in zip(ids,files)},clock=sha(weight),reconstruction=hashlib.sha256(WORKER.encode()).hexdigest(),
         rows=rows))
    assert max(r['max_error']for r in rows)<1e-5
    print(rows)

if __name__=='__main__':verify()
