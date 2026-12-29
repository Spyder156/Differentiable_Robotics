"""Physically independent held-out fork return estimate with a sensor-only prediction lock."""
from pathlib import Path
import argparse
import hashlib
import json
from datetime import datetime,timezone
import numpy as np
from protocol import write,sha


def register(credit):
    out=credit/'blind_forks'
    rows=[]
    for task in (0,4):
        for suite in ('spatial','object','goal','10'):
            k=f'{suite}_t{task:02d}_i23'
            h=int.from_bytes(hashlib.sha256(('matched-dual-fork-v1/'+k).encode()).digest()[:8],'big')
            rows.append(dict(id=k,suite=suite,task=task,init=23,split='blind',wave=1,fallback_tick=(3+h%3)*20,fallback_age=5+(h//3)%10))
    write(out/'protocol.json',dict(source_sha=sha(credit/'protocol.json'),rows=rows,
        interventions='Same fixed11 compact actor, one prospective second launch at calibrated source opportunity vs delaying it to age15, both paid and two calls per full 20-block. Return to fixed10 thereafter. All 8 fresh layouts separated from 17/36 training,7 source validation,12/42 free policy rollouts.',
        release='Only pre-decision stereo/q/previous native controls, committed plan, language and age are exposed. Unavailable opportunities retained. The labels and post-fork trajectories remain with the evaluator until both independently fitted treatment assignments are sealed. No tuning with these outcomes.',
        comparison='Causal terminal-return-trained clock readout vs additionally adapting the observation mixer on its clock-only copy, direct+all-channel signed turn. Real measured paired futures at one opportunity, not a full multi-decision rollout. Separate six familiar and two withheld long-instruction cases; finite support is eight physical starts.'),True)
    lock=out/'protocol_lock.json'
    if not lock.is_file():write(lock,dict(sha=sha(out/'protocol.json'),at=datetime.now(timezone.utc).isoformat()),True)


def export(credit, dirname="blind_forks", cases=None):
    out=credit/dirname;protocol=json.loads((out/'protocol.json').read_text())
    roster=protocol["rows"] if cases is None else cases
    inputs=[];availability=[]
    for r in roster:
        files=[out/'branches'/(r['id']+'_'+k+'.npz') for k in ('now','wait')]
        with np.load(files[0]) as a,np.load(files[1]) as b:
            ft=int(a['fork']);wt=int(b['fork']);assert ft==wt
            avail=ft>=0
            if avail:
                same=all(np.array_equal(a[k],b[k]) for k in ('front','wrist','q','prev','language','plan','age'))
                parity=all(np.array_equal(a[k][:ft+1],b[k][:ft+1]) for k in ('physics','front_hash','wrist_hash','q_hash'))
                assert same and parity and np.array_equal(a['a'][:ft],b['a'][:ft])
                inputs.append(dict(id=r['id'],**{k:a[k].copy() for k in ('front','wrist','q','prev','language','plan','age')}))
            availability.append(dict(id=r['id'],suite=r['suite'],task=r['task'],init=r['init'],fork=ft,eligible=avail))
    assert inputs;d={k:np.stack([v[k] for v in inputs]) for k in inputs[0]}
    dest=out/'observed.npz';tmp=dest.with_name('observed.partial')
    with tmp.open('wb') as f:np.savez_compressed(f,**d)
    if dest.exists():assert sha(dest)==sha(tmp);tmp.unlink()
    else:tmp.replace(dest)
    write(out/'available.json',availability,True)
    receipt=out/'acquisition.complete'
    if not receipt.exists():write(receipt,dict(cases=len(roster),registered=len(protocol["rows"]),exposed=len(inputs),protocol=sha(out/'protocol.json'),observed=sha(dest),availability=sha(out/'available.json'),at=datetime.now(timezone.utc).isoformat()),True)
    print(receipt.read_text())


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('action',choices=['register','export']);a=p.parse_args();(register if a.action=='register' else export)(a.root)
