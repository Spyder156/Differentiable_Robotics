"""Seal the local numerical and physical source evidence before the trainer relinquishes the worker."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from eligibility import resolve


RUNGS=(128,512,2048)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def head_digest(path):
    total=hashlib.sha256()
    with np.load(path,allow_pickle=False) as f:
        for key in sorted(f.files):
            total.update(key.encode())
            total.update(np.ascontiguousarray(f[key]).tobytes())
    return total.hexdigest()


def dispositions(root, after_intake):
    evidence=root/'return_evidence'
    cutoff=read(root/'worker/clock.json')['deadline_epoch']-45*60
    if after_intake and time.time()<cutoff:
        raise ValueError('The registered compute-intake deadline is still in the future.')
    out={}
    for arm,admission in [('geometry_attention','attention_capacity'),('native_cost_return','cost_admission')]:
        marker=evidence/(admission+'.json')
        if marker.exists():
            out[arm]='admitted' if read(marker)['admitted'] else 'declined_by_measured_capacity'
        elif arm=='native_cost_return' and out['geometry_attention']=='declined_by_measured_capacity':
            out[arm]='prerequisite_not_admitted'
        elif after_intake:
            out[arm]='unstarted_at_intake_cutoff'
        else:
            return None
    return out


def verify(root, after_intake=False):
    marker=root/'benchmark/training.archived.json'
    if marker.exists():
        return read(marker)
    states=dispositions(root,after_intake)
    if states is None:
        return
    if states['native_cost_return']=='admitted':
        held=root/'native/cost_trials/native_cost_return/step002048'
        if not (held/'verified.json').exists():
            return
        released=read(held/'verified.json')
        assert released['cases']==80 and len(released['files'])==80
        for case,h in released['files'].items():
            if not (held/(case+'.npz')).is_file():
                return
            assert sha(held/(case+'.npz'))==h
    packages=[(arm,n) for n in RUNGS for arm in ('native','native_return','geometry_return')]
    packages.extend((arm,2048) for arm,state in states.items() if state=='admitted')
    source_registry=read(root/'benchmark/source_plan.json')
    inventory=[]
    for arm,step in packages:
        tag=f'step{step:06d}'
        package=root/'outputs'/arm/tag
        if not (package/'receipt.json').is_file():
            return
        p=read(package/'receipt.json')
        base=root/p['base']
        assert sha(base/'receipt.json')==p['base_receipt_sha256']
        row=dict(arm=arm,logical_rung=step,supervised_updates=read(base/'receipt.json')['updates'],
                 base_sha=p['base_receipt_sha256'],package_sha=sha(package/'receipt.json'))
        if arm=='native':
            inventory.append(row)
            continue
        evidence=root/'return_evidence'/arm/tag
        if not (evidence/'verified.json').exists() or not (package/'law.npz').exists():
            return
        assert sha(package/'law.npz')==p['law_file_sha256']
        assert head_digest(package/'law.npz')==p['law_sha256']
        assert sha(evidence/'verified.json')==p['source_return_receipt_sha256']
        src=read(evidence/'verified.json')
        files=[]
        for i,group in enumerate(source_registry[str(step)]):
            batch=evidence/f'batch{i}'
            u=src['updates'][i]
            group,mask_sha=resolve(root,step,i,group)
            assert [r['id'] for r in group]==u['source_cases']
            if mask_sha:assert u.get('common_mask_sha256')==mask_sha
            if not all((batch/f).is_file() for f in ('after.npz','optimizer.npz','update.json')):
                return
            assert read(batch/'update.json')==u and head_digest(batch/'after.npz')==u['after']
            for c,sgn in zip(group,u['episode_rewards']):
                name=c['id']
                record=batch/(name+'.json')
                raw=batch/(name+'.npz')
                compact=batch/(name+'.summary.npz')
                if not all(f.is_file() for f in (record,raw,compact)):
                    return
                r=read(record)
                assert r['case']==c and r['behavior']==u['before'] and r['model']==p['base_receipt_sha256']
                assert r['goal']==all(r['official_flags']) and sgn==(1 if r['goal'] else -1)
                assert r['initial'][0]==r['reset_metrics']['matched_initial_sha256'] and max(r['reset_metrics']['pixel_max'])<=1
                assert sha(raw)==r['raw_sha256'] and sha(compact)==r['compact_sha256']
                files.append((name,r['raw_sha256'],r['compact_sha256']))
        assert len(files)==sum(u['episodes'] for u in src['updates']) and src['updates'][-1]['after']==p['law_sha256']
        row.update(physical_source_episodes=len(files),source_sha=p['source_return_receipt_sha256'],
                   law_file_sha=p['law_file_sha256'],law_tensor_sha=p['law_sha256'],
                   source_record_digests=files)
        inventory.append(row)
    primary=sum(r.get('physical_source_episodes',0) for r in inventory if r['arm'] in ('native_return','geometry_return'))
    expected=sum(len(resolve(root,n,i,g)[0]) for n in RUNGS for i,g in enumerate(source_registry[str(n)]))*2
    assert primary==expected
    doc=dict(verified_epoch=time.time(),primary_packages=9,primary_source_episodes=primary,registered_source_episodes=240,
             total_verified_source_episodes=sum(r.get('physical_source_episodes',0) for r in inventory),
             supplemental_source_status=states,packages=inventory,
             scope='HDD data and generating-law verification. The simulator owns the original 720 held raw receipts. Full-size trained deterministic tensor materialization is separately certified by each outputs/{stock,turn}/step*/hdd_restore.json.',
             no_remaining_source_compute=True)
    tmp=marker.with_suffix('.partial')
    tmp.write_text(json.dumps(doc,indent=2)+'\n')
    tmp.replace(marker)
    return doc


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--allow-unstarted-after-intake',action='store_true')
    args=parser.parse_args()
    result=verify(args.root,args.allow_unstarted_after_intake)
    print('Training closure verified.' if result else 'Awaiting complete physical source/optional receipts.')
