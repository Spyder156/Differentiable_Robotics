"""Run the full joint controller and its same-weight fixed-clock knockout from fresh states."""
from pathlib import Path
import json
import hashlib
import time
import torch
from native_engine import Assets,Native,SUITES
from train_actor import ROOT,digest,atomic
from joint import System,VARIANTS

CASES=[(su,t,i) for i in (6,29) for t in (1,4) for su in SUITES]


def run():
    native=Native(ROOT,18800)
    try:
        for seed in (11,22,33):
            for method in ('prior',*VARIANTS):
                b=Assets(ROOT,'straight',seed)
                if method=='prior':
                    gate,threshold,clock_sha=b.clock('signed','offline');signed_kind='signed'
                    ancestry=dict(motor=b.ck,clock=clock_sha)
                else:
                    p=ROOT/'joint'/f'{method}_{seed}.pt'
                    while not p.with_suffix('.json').is_file():time.sleep(8)
                    obj=json.loads(p.with_suffix('.json').read_text())
                    if digest(p)!=obj['weights'] or obj['sources']['actor']!=b.ck:raise ValueError('Joint calibration receipt changed')
                    ck=torch.load(p,weights_only=True);net=System(method).cuda().eval();net.load_state_dict(ck['weights'])
                    b.actor=net.actor;b.stream.encoder=net.image;b.ck=obj['weights']
                    signed_kind='direct' if method=='direct' else 'signed'
                    gate=net.clock;threshold=ck['threshold'];clock_sha=obj['weights']
                    ancestry=dict(checkpoint=obj['weights'],source=obj['sources'],joint_code=digest(Path(__file__).with_name('joint.py')))
                body=dict(base=b.spec_hash,method=method,seed=seed,ancestry=ancestry,script=digest(Path(__file__)),protocol=digest(Path(__file__).with_name('JOINT.md')))
                lp=ROOT/'locks'/f'joint_{method}_{seed}.json'
                if lp.exists() and json.loads(lp.read_text())!=body:raise ValueError('Joint native lock changed')
                atomic(lp,body);b.spec_hash=digest(lp)
                for label in ('fixed','learned'):
                    kind='fixed' if label=='fixed' else signed_kind
                    native.run(b,kind,None if label=='fixed' else gate,threshold,'' if label=='fixed' else clock_sha,CASES,
                               ROOT/'native/joint'/f'{method}_{seed}_{label}')
    finally:native.close()


if __name__=='__main__':run()
