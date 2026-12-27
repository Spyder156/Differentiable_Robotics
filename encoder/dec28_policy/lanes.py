"""Fairly schedule independent native supplements within measured RAM and GPU headroom."""
import subprocess
import time
from pathlib import Path
import json
import os
import sys

ROOT=Path('/workspace/aktok/dec28_policy')


def anonymous_rss():
    stats=dict(l.split() for l in Path('/sys/fs/cgroup/memory/memory.stat').read_text().splitlines())
    return int(stats['total_rss'])/1e9


def gpu():
    return int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip())


def main():
    # Keep the paired primary runners intact. Each extra lane may start four long-lived native environments.
    scripts={
        'reward_native':(['reward_native.py'],'reward',320),
        'joint_native':(['joint_native.py'],'joint',384),
        'breakdown':(['breakdown.py','native'],'breakdown',256),
        'transfer':(['transfer.py'],'transfer',216),
        'adaptation':(['adaptation_native.py'],'adaptation',18),
    }
    active={}
    def done(job):
        args,folder,count=scripts[job]
        path=ROOT/'adaptation' if job=='adaptation' else ROOT/'native'/folder
        return sum(1 for p in path.glob('*.json' if job=='adaptation' else '*/*.npz'))>=count
    def ready(job):
        need={'reward_native':[f'{r}_{s}' for s in (11,22,33) for r in ('dino','predictive','straight')],'transfer':['dino_11','predictive_11','straight_11','dino_22','predictive_22','straight_22'],
              'breakdown':['dino_11','straight_11'],'joint_native':[],'adaptation':[f'{r}_{s}' for s in (11,22,33) for r in ('dino','predictive','straight')]}
        if not all((ROOT/'native'/(tag+'.complete')).exists() for tag in need[job]):return False
        if job=='joint_native':return len(list((ROOT/'joint').glob('*.json')))==9 and len(list((ROOT/'native/follower').glob('*/*.npz')))==192
        return True
    while not all(done(job) for job in scripts):
        for label,p in list(active.items()):
            if p.poll() is not None:
                if p.returncode:print('Child exited',label,p.returncode,flush=True);time.sleep(30)
                del active[label]
        if len(active)<2 and anonymous_rss()<39.5 and gpu()<15800:
            for job,(args,_,_) in scripts.items():
                if job in active or done(job) or not ready(job):continue
                print('Start',job,'RSS GB',anonymous_rss(),'VRAM MiB',gpu(),flush=True)
                with (ROOT/'logs'/(job+'.log')).open('a') as log:
                    active[job]=subprocess.Popen([sys.executable,'-u',str(ROOT/'code'/args[0]),*args[1:]],cwd=ROOT,stdout=log,stderr=log)
                # Allow resident set to materialize before another admission.
                time.sleep(45);break
        time.sleep(15)


if __name__=='__main__':main()
