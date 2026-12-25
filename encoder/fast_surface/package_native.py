"""Seal the source-selected single fast camera and 30 matched dense placement references."""
import argparse
from datetime import datetime,timezone
from hashlib import sha256
import json
from pathlib import Path
from shutil import copy2


def digest(p):return sha256(p.read_bytes()).hexdigest()


def prepare(study,official):
    out=study/'native_deployment';source=Path(__file__).parent
    for sub in ('code','heads','reference'):(out/sub).mkdir(parents=True,exist_ok=True)
    lock=json.loads((official/'native/lock.json').read_text())
    if digest(official/'code/native.py')!=lock['inference'] or digest(official/'code/fit.py')!=lock['heads_source'] or digest(official/'heads/lock.json')!=lock['heads']:
        raise RuntimeError('Reference public-policy inference or heads changed')
    expected=json.loads((study/'innovation/freeze.json').read_text())['weights']['pixels_s11.pt']
    if digest(study/'innovation/models/pixels_s11.pt')!=expected:raise RuntimeError('Required camera checksum differs')
    gate=json.loads((study/'innovation/native_candidate.json').read_text())
    if gate['selected']!='pixels_s11':raise RuntimeError('The source-validation rule selected another camera.')
    files={};jobs=[]
    for name in ['student.py','bridge.py','cached_teacher.py','native_innovation.py']:jobs.append((source/name,'code/'+name))
    jobs.extend([(source/'launch_native.sh','launch_native.sh'),(official/'code/native.py','code/official_clock.py'),(official/'code/fit.py','code/fit.py'),(study/'innovation/models/pixels_s11.pt','pixels_s11.pt'),(study/'innovation/native_candidate.json','native_candidate.json'),(study/'innovation/freeze.json','camera_freeze.json'),(official/'heads/lock.json','heads/lock.json'),(official/'native/lock.json','reference/lock.json')])
    for mode in ['geometry','free']:
        for seed in [11,22,33]:
            name=f'{mode}_{seed}.pt';jobs.append((official/'heads'/name,'heads/'+name))
    for task in range(10):
        for mode in ['geometry','free','fixed8']:
            name=f't{task:02d}_i14_{mode}.npz';jobs.append((official/'native'/name,'reference/'+name))
    for src,dest in jobs:
        files[dest]=digest(src)
        if (out/dest).exists() and digest(out/dest)!=files[dest]:raise RuntimeError('Existing sealed file differs: '+dest)
        if not (out/dest).exists():copy2(src,out/dest)
    spec=dict(utc=datetime.now(timezone.utc).isoformat(),source='All weights, architecture and source-based eligibility frozen before native launch. Previously reported original dense placement outcomes are used as the paired reference. Held-out offline comparison already inspected. No new camera or threshold selection.',
              tasks=list(range(10)),suite='10',init=14,modes=['geometry','free','fixed8'],candidate='pixels_s11; original frozen DINO every eight ticks, cheap exterior image correction, exact cached language/time surface every tick',motor='Public pi0.5-LIBERO, shared call-count/tid/init noise seed from original driver; same frozen three-member clock ensembles, 2 plans per 16 commands.',
              placement='All 30 matched deployments; verify simulation and initial cameras, exact initial proposal, actual applied 7-D commands after each launch, and fixed-clock full-trajectory parity.',
              timing='Per-control camera, clock, public motor RPC, simulator, total observed time. Dense shadow timing evaluates identical states/images after live trial; prior dense archive has no full end-to-end timers. Report candidate total measured and dense shadow camera/head overhead separately.',
              files=files)
    destination=out/'protocol.json'
    if destination.exists():
        old=json.loads(destination.read_text());spec['utc']=old['utc']
        if old!=spec:raise RuntimeError('Changed registration')
    else:destination.write_text(json.dumps(spec,indent=2))
    print('Frozen 30 native scene/condition comparisons',digest(destination),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',type=Path);p.add_argument('official',type=Path);args=p.parse_args();prepare(args.study,args.official)

