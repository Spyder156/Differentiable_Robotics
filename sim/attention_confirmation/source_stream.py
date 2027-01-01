"""Fit on the prepared GPU while keeping demonstration bytes in process-owned RAM."""
import contextlib
import hashlib
import json
import os
from pathlib import Path
import sys
import tarfile

import torch
import cameras
from train import fit, write_json


def main():
    root=Path(__file__).resolve().parent
    calib=root/'calibration';calib.mkdir(exist_ok=True)
    handles=[]
    with tarfile.open(fileobj=sys.stdin.buffer,mode='r|*') as source:
        for member in source:
            if not member.isfile():
                continue
            name=Path(member.name).name
            if not name.endswith('.npz') or not name.startswith(('train_','validation_')):
                raise ValueError(f'Unexpected source entry {name}')
            fd=os.memfd_create(name);handles.append(fd)
            b=source.extractfile(member).read();written=os.write(fd,b)
            if written!=len(b):raise IOError('Short memfd source write')
            p=calib/name
            if p.is_symlink():p.unlink()
            p.symlink_to(f'/proc/{os.getpid()}/fd/{fd}')
    if len(handles)!=414:
        raise ValueError(f'Unexpected count {len(handles)}')
    cfg=json.loads((root/'pilot_protocol.json').read_text())
    torch.set_num_threads(2)
    with tarfile.open(fileobj=sys.stdout.buffer,mode='w|') as sink,contextlib.redirect_stdout(sys.stderr):
        for kind in ('dino','inertia'):
            ds=cameras.Data(root,calib,kind,cfg)
            for mode in ('current','history'):
                ds.history=mode=='history'
                out=root/'cameras'/(kind+'_'+mode);out.mkdir(parents=True,exist_ok=True)
                for name in ('tasks.json','text_clip.npz'):
                    p=out/name
                    if not p.exists():p.symlink_to(root/name)
                for seed in (11,22,33):
                    fit(out,None,ds,cfg,seed,False,model_type=cameras.Head)
                    paths=[(out/'fit'/f'frozen_{seed}').with_suffix(s) for s in ('.pt','.npz','.json')]
                    info=json.loads(paths[-1].read_text())
                    if hashlib.sha256(paths[0].read_bytes()).hexdigest()!=info['checkpoint_sha256']:
                        raise IOError('Source checkpoint hash mismatch')
                    for p in paths:sink.add(p,arcname=str(p.relative_to(root)),recursive=False)
                    for p in paths:p.unlink()
            del ds
        marker=root/'camera_fits_complete.json'
        write_json(marker,dict(models=12,source_worker='prepared RTX 4090',registered_gpu=torch.cuda.get_device_name(),source_files=len(handles),
                  protocol=hashlib.sha256((root/'camera_protocol.json').read_bytes()).hexdigest()))
        sink.add(marker,arcname=marker.name,recursive=False)
    for p in calib.glob('*.npz'):
        if p.is_symlink() and os.readlink(p).startswith(f'/proc/{os.getpid()}/fd/'):p.unlink()
    for fd in handles:os.close(fd)

if __name__=='__main__':
    main()
