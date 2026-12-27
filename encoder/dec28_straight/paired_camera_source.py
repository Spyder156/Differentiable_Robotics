"""Archive the exact deployed camera programs and confirm their committed versions."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess


FILES=('paired_camera_reach.py','offgrid_stream.py','closed_reach.py','straight_model.py','counterfactual_capture.py')


def capture(folder,host,port,key):
    records={}
    for phase,commit,remote in [('balanced','be49277','/dev/shm/dec28_paired_camera'),('all_seeds','7d3541c','/dev/shm/dec28_paired_cross')]:
        command=f'cd {remote} && sha256sum '+' '.join(FILES)
        lines=subprocess.check_output(['ssh','-o','BatchMode=yes','-i',key,'-p',str(port),host,command],text=True)
        locked={name:digest for digest,name in (line.split() for line in lines.splitlines())}
        assert set(locked)==set(FILES)
        dst=folder/'source'/phase;dst.mkdir(parents=True,exist_ok=True)
        revision=subprocess.check_output(['git','rev-parse',commit],text=True).strip()
        for name,digest in locked.items():
            data=subprocess.check_output(['git','show',revision+':encoder/dec28_straight/'+name])
            assert sha256(data).hexdigest()==digest,(phase,name)
            (dst/name).write_bytes(data)
        records[phase]=dict(git_commit=revision,source_sha256=locked)
    out=folder/'source_versions.json';out.write_text(json.dumps(records,indent=1))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('host');p.add_argument('port',type=int);p.add_argument('key')
    a=p.parse_args();capture(a.folder,a.host,a.port,a.key)
