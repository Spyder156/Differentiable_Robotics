"""Restore the newly initialized A100 buffers one at a time from pinned CPU graphs and corrections."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def run(root,python):
    ir=root/'outputs/initial_ir';patches=ir/'all_patches';dest=root/'outputs/random/s11/arrays';dest.mkdir(parents=True,exist_ok=True)
    specs=json.loads((ir/'all.json').read_text());expected=json.loads((ir/'verified.json').read_text())
    manifest=patches/'corrections.json';assert sha(manifest)==expected['manifest_sha']
    cards=json.loads(manifest.read_text());actual=json.loads((root/'outputs/random/s11/turn.json').read_text())['leaves']
    assert set(cards)==set(specs)==set(actual) and len(cards)==expected['leaves']
    assert all(specs[k]['sha256']==actual[k]['sha256']==cards[k]['gpu_sha256'] for k in specs)
    total=0
    for name,s in specs.items():
        patch=patches/(s['name']+'.correction');assert sha(patch)==cards[name]['patch_sha256'];total+=patch.stat().st_size
    assert total==expected['correction_bytes']
    report=root/'benchmark/initializer_restoration.json'; summary={}
    cores=','.join(map(str,sorted(os.sched_getaffinity(0))[:2]))
    script=Path(__file__).resolve().parents[2]/'sim/equal_backends/pi05/init_corrections.py'
    for name,s in sorted(specs.items(),key=lambda pair:pair[1]['bytes']):
        key=s['name'];p=dest/key
        already=p.is_file() and p.stat().st_size==s['bytes'] and sha(p)==s['sha256']
        if not already:
            cmd=['systemd-run','--user','--scope','--quiet','-p','MemoryMax=14G','-p','MemorySwapMax=0','-p','CPUQuota=180%',
                 'env','JAX_PLATFORMS=cpu','XLA_FLAGS=--xla_cpu_multi_thread_eigen=false','OPENBLAS_NUM_THREADS=1','OMP_NUM_THREADS=1',
                 'taskset','-c',cores,'nice','-n','15',str(python),str(script),str(ir),str(dest),str(patches),
                 '--manifest-name','all.json','--key-only',key,'--decode']
            subprocess.run(cmd,check=False)
        ok=p.is_file() and p.stat().st_size==s['bytes'] and sha(p)==s['sha256']
        summary[name]=dict(verified=ok,bytes=s['bytes'],existing_new_benchmark_leaf=already)
        doc=dict(correction_bundle_sha=expected['manifest_sha'],total_correction_bytes=total,
                 verified_leaves=sum(v['verified'] for v in summary.values()),registered_leaves=len(specs),
                 verified_bytes=sum(v['bytes'] for v in summary.values() if v['verified']),complete=len(specs)==sum(v['verified'] for v in summary.values()),
                 leaves=summary)
        tmp=report.with_suffix('.partial');tmp.write_text(json.dumps(doc,indent=2)+'\n');tmp.replace(report)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('python',type=Path);run(**vars(p.parse_args()))
