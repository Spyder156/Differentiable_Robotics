"""Dispatch independently sealed checkpoints without choosing deployments by test outcome."""
import argparse
import fcntl
import hashlib
import json
import time
from pathlib import Path
import torch
from native_engine import Assets,Native,TEST,STRESS
from episodic import adapt
from train_actor import ROOT,SEEDS,REPRS,atomic


def main(root,port,lane):
    # Native CPU/GPU deployment is individually locked per actor. A new lane can safely join.
    native=Native(root,port);assets=None
    try:
        while True:
            acted=False
            for seed in SEEDS:
                for rep in REPRS:
                    tag=f'{rep}_{seed}';guard=root/'logs'/(tag+'.mutex');done=root/'native'/(tag+'.complete')
                    if done.exists() or not all((root/'models'/(tag+suffix)).is_file() for suffix in ('.pt','.json')):continue
                    with guard.open('a') as lock:
                        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                        except BlockingIOError:continue
                        baseline=root/'native/test'/(tag+'_fixed')
                        ready=all((root/'routers'/f'{tag}_{k}.json').exists() for k in ('signed','direct'))
                        if not ready and baseline.exists() and len(list(baseline.glob('*.npz')))==len(TEST):continue
                        if assets is None or (assets.variant,assets.seed)!=(rep,seed):assets=Assets(root,rep,seed)
                        m,th,h=assets.clock('fixed','offline');native.run(assets,'fixed',m,th,h,TEST,baseline)
                        if not ready:continue
                        for kind in ('fixed','signed','direct'):
                            if kind!='fixed':
                                offline,th,h=assets.clock(kind,'offline');adapt(root,assets,kind,offline,th,h,native)
                            m,th,h=assets.clock(kind,'episodic')
                            target=root/'native/test'/f'{tag}_{kind}';native.run(assets,kind,m,th,h,TEST,target)
                            for noisy in (False,True):
                                native.run(assets,kind,m,th,h,STRESS,root/'native/disturbance'/f'{tag}_{kind}_{int(noisy)}',stress=noisy)
                        done.write_text('complete\n');acted=True
            if all((root/'native'/f'{r}_{s}.complete').exists() for r in REPRS for s in SEEDS):return
            if not acted:time.sleep(12)
    finally:native.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=18600);p.add_argument('--lane',type=int,default=0);a=p.parse_args();main(ROOT,a.port,a.lane)
