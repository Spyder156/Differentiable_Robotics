"""Stream existing native RGB frames through two frozen FP32 cameras without disk staging."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import time
import numpy as np


def sha(file):return hashlib.sha256(file.read_bytes()).hexdigest()


def receive(pipe):
    header=pipe.read(8)
    if not header:return None
    n=struct.unpack('!Q',header)[0];value=pipe.read(n)
    if len(value)!=n:raise EOFError('Incomplete camera feature packet')
    return value


def send(pipe,data):
    pipe.write(struct.pack('!Q',len(data)));pipe.write(data);pipe.flush()


def worker():
    import torch
    from torch import nn
    from torch.nn import functional as F
    from transformers import Dinov2Model
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    root=Path('/workspace/aktok');hf=root/'hf/hub/models--facebook--dinov2-base'
    snap=hf/'snapshots'/(hf/'refs/main').read_text().strip()
    raw=Dinov2Model.from_pretrained(str(snap),local_files_only=True).eval().cuda()
    v1=Dinov2Model.from_pretrained(str(snap),local_files_only=True).eval().cuda()
    path=root/'encoder_v1c/encoder_v1c_step6000.pt';weights=torch.load(path,map_location='cpu',weights_only=True)
    v1.load_state_dict(weights['backbone']);cls=nn.Sequential(nn.Linear(768,512),nn.GELU(),nn.Linear(512,256)).eval().cuda()
    grid_head=nn.Linear(768,128).eval().cuda();cls.load_state_dict(weights['head_cls']);grid_head.load_state_dict(weights['head_grid'])
    with np.load('/dev/shm/dec27_repr/projections.npz') as f:proj={key:torch.tensor(f[key],device='cuda') for key in f}
    mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None];std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    meta=dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,v1c=sha(path),projection=sha(Path('/dev/shm/dec27_repr/projections.npz')),snapshot=snap.name,raw_weights=sha(snap/'model.safetensors'),source=sha(Path(__file__)))
    send(sys.stdout.buffer,json.dumps(meta).encode())
    with torch.inference_mode():
        while blob:=receive(sys.stdin.buffer):
            with np.load(io.BytesIO(blob)) as f:rgb=f['rgb']
            result={'dino':[],'inertia':[]}
            for chunk in np.array_split(rgb,(len(rgb)+11)//12):
                x=(torch.from_numpy(chunk).cuda().permute(0,3,1,2).float()/255-mean)/std
                for name,model,i in [('dino',raw,0),('inertia',v1,2)]:
                    z=model(pixel_values=x).last_hidden_state;g=F.adaptive_avg_pool2d(z[:,1:].reshape(-1,16,16,768).permute(0,3,1,2),4).permute(0,2,3,1).reshape(len(x),16,768)
                    c=z[:,0]
                    if i:c=cls(c);g=grid_head(g)
                    c=(c-proj[f'mu{i}'])@proj[f'basis{i}'];g=(g-proj[f'mu{i+1}'])@proj[f'basis{i+1}']
                    result[name].append(torch.cat([c[:,None],g],1).reshape(len(x),544).half().cpu().numpy())
            out=io.BytesIO();np.savez(out,**{k:np.concatenate(v) for k,v in result.items()});send(sys.stdout.buffer,out.getvalue())


def client(root):
    folder=root/'offgrid';clock=root.parent/'dec28_clock/continuous'
    directory=folder/'features';directory.mkdir(parents=True,exist_ok=True)
    protocol=json.loads((clock/'protocol.json').read_text())
    source=json.loads((root/'counterfactual/protocol.json').read_text())['rows']
    calibration=[r for r in source if r['split'] in ('train','validation')][::36]
    key=Path.home()/'.runpod/ssh/runpodctl-ssh-key'
    cmd=['ssh','-o','BatchMode=yes','-i',str(key),'-p','28201','root@213.173.110.156',
         'env USE_HUB_KERNELS=0 python -u /dev/shm/dec28_straight/offgrid_stream.py worker']
    with (folder/'gpu.log').open('a') as log:
        proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log)
        try:
            meta=json.loads(receive(proc.stdout));(folder/'runtime.json').write_text(json.dumps(meta,indent=2))
            def camera(images):
                payload=io.BytesIO();np.savez_compressed(payload,rgb=images);send(proc.stdin,payload.getvalue())
                answer=receive(proc.stdout)
                if not answer:raise RuntimeError('Remote camera stopped; see offgrid/gpu.log')
                return answer
            with np.load(root/'runtime/projections.npz') as f:
                scale=np.concatenate([np.linalg.norm(f['basis0'],axis=0),np.tile(np.linalg.norm(f['basis1'],axis=0),16)])
            evidence=[]
            for row in calibration:
                key=row['key']
                with np.load(root/'counterfactual/scenes'/(key+'.npz')) as f:images=np.concatenate([f['history'],f['rgb'].reshape(-1,224,224,3)])
                with np.load(io.BytesIO(camera(images))) as measured,np.load(root/'precision_physical/features'/(key+'.npz')) as base:
                    rec={}
                    for name,z in [('dino',(base['dino32']*scale).astype('float16')),('inertia',base['white32'])]:
                        x=measured[name].astype('float64');y=z.astype('float64')
                        center=x-x[3];ref=y-y[3]
                        rec[name]=dict(relative_rms=float(np.linalg.norm(x-y)/np.linalg.norm(y)),motion_relative_rms=float(np.linalg.norm(center-ref)/max(np.linalg.norm(ref),1e-12)))
                    evidence.append(dict(key=key,values=rec))
            (folder/'source_parity.json').write_text(json.dumps(evidence,indent=2))
            worst=max(v['motion_relative_rms'] for e in evidence for v in e['values'].values())
            if worst>.04:raise RuntimeError(f'Source camera implementation drift {worst}; re-encode source on this worker')
            for r in protocol['cases']:
                path=clock/'scenes'/(r['key']+'.npz');out=directory/path.name
                if out.exists():continue
                while not path.exists():time.sleep(8)
                with np.load(path) as f:images=np.concatenate([f['rgb'][None],f['images'].reshape(-1,224,224,3)])
                assert images.shape==(43,224,224,3);blob=camera(images)
                with np.load(io.BytesIO(blob)) as f:assert all(f[k].shape==(43,544) for k in ('dino','inertia'))
                tmp=out.with_suffix('.part');tmp.write_bytes(blob);tmp.replace(out)
            files={p.name:sha(p) for p in sorted(directory.glob('*.npz'))};assert len(files)==66
            (folder/'features.json').write_text(json.dumps(dict(source=sha(Path(__file__)),files=files,protocol=sha(folder/'protocol.json')),indent=2))
        finally:
            proc.stdin.close();proc.wait(timeout=45)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['client','worker']);parser.add_argument('root',type=Path,nargs='?');a=parser.parse_args()
    if a.mode=='worker':worker()
    else:client(a.root)

