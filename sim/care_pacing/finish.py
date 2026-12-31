"""Rehash the full physical archive and package its portable reader, code and evidence."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import zipfile
from register import H,ROOT,OLD,FORK,seal,sha
import numpy as np
from iteration import load_iteration
from extensions import EXT
from audit import check

HERE=Path(__file__).resolve().parent


def finish():
    folders=[ROOT/g for g in ('sentinel','calibration','reference','constant','learned')]
    folders += [EXT/g for g in ('donor','on_source','on_validation','on_test')]
    records=[];counts={}
    for base in folders:
        info=json.loads((base/'collected.json').read_text());assert info['transport']==sha(base/'transport.jsonl') and info['lock']==sha(base/'lock.json')
        index={r['name']:r for r in (json.loads(line)for line in (base/'transport.jsonl').read_text().splitlines())}
        assert len(index)==info['count']
        totals=dict(episodes=0,controls=0,goal=0,plans=0)
        for name,z in sorted(index.items()):
            p=base/name
            rec=check(p,info['lock']);assert p.stat().st_size==int(z['size']) and rec['sha256']==z['sha']
            for k,r in [('episodes',1),('controls',rec['steps']),('goal',rec['success']),('plans',rec['calls'])]:totals[k]+=r
            records.append(dict(path=str(p.relative_to(ROOT)),size=p.stat().st_size,sha256=z['sha']))
        counts[str(base.relative_to(ROOT))]=totals
    seal(ROOT/'physical_manifest.json',records)
    source=ROOT/'code';source.mkdir(exist_ok=True)
    for f in sorted(HERE.glob('*')):
        if not f.is_file()or f.suffix not in ('.py','.md'):continue
        out=source/f.name
        if out.is_file():assert sha(out)==sha(f)
        else:shutil.copyfile(f,out)
    reusable=ROOT/'actuator';reusable.mkdir(exist_ok=True)
    assets={n:p for label,source_model in [('fixed_motor',H/'fair_motion/models/fixed_11_9600.pt'),('turn_observer',OLD/'fits/true_turn_11.pt')] for n,p in [(label+'.pt',source_model),(label+'.json',source_model.with_suffix('.json'))]}
    for name,origin in assets.items():
        dest=reusable/name
        if dest.is_file():assert sha(dest)==sha(origin)
        else:shutil.copyfile(origin,dest)
    files=['deployed_sampling_budget.json','source_support.json','amendment_provenance.json','equal_update_protocol.json','heads_individual.pt','heads_final480.pt','extensions/second_individual.pt','extensions/second_final480.pt','lineage.json','refit_parity.json','live_seed11.json','live_seed22.json','live_seed33.json','causal_feature_parity.json','runtime_provenance.json','blinded_reset_audit.json','protocol.json','training_protocol.json','fit.json','heads.pt','weights_lock.json','primary_native.json','factorial.json',
           'heldout_fork_choice_lock.json','heldout_single_event.json','heldout_fork_choices.json',
           'calibration_first_pulse.json','calibration_first_pulse.png','final_first_pulse.json','final_first_pulse.png',
           'extensions/protocol.json','extensions/report.json','extensions/second_lock.json','extensions/second.pt',
           'extensions/on_source_verified.json','extensions/on_validation_verified.json','extensions/tapes.json','reader_verified.json',
           'physical_manifest.json','sentinel/parity.json']
    compact=ROOT/'training_data'
    for split in ('fit','validation'):
        destination=compact/split;destination.mkdir(parents=True,exist_ok=True)
        for f in ('compact.npz','rewards.npz','verified.json'):
            source_file=FORK/split/'release'/f;destination_file=destination/f
            if destination_file.exists():assert sha(source_file)==sha(destination_file)
            else:shutil.copyfile(source_file,destination_file)
    for stage in ('on_source','on_validation'):
        x,y,groups=load_iteration(stage)
        destination=compact/(stage+'.npz')
        if not destination.exists():np.savez_compressed(destination,x=x,returns=y,groups=groups)
        with np.load(destination) as d:assert np.array_equal(d['x'],x) and np.array_equal(d['returns'],y)
    members=[ROOT/f for f in files]+list((ROOT/'reader').rglob('*'))+list(source.glob('*'))+list(reusable.glob('*'))
    members.extend(compact.rglob('*'))
    members.extend(ROOT.glob('heldout_fork_*.json'))
    for pattern in ('cursor_lag_seed*.json','query_exposure_seed*.json','fixed_clock_seed11.json','fixed_weighted11_applied_channels.json'):
        members.extend(ROOT.glob(pattern))
    members.extend((ROOT/'sentinel/producer').glob('*.py'))
    members.extend((ROOT/'source_replay').rglob('*'))
    for base in folders:members.extend([base/'lock.json',base/'transport.jsonl',base/'collected.json'])
    members=sorted({p for p in members if p.is_file()});assert all((ROOT/f).is_file()for f in files)
    dest=ROOT/'pacing_evidence.zip';tmp=dest.with_suffix('.part')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3)as z:
        for p in members:z.write(p,str(p.relative_to(ROOT)))
    tmp.replace(dest)
    with zipfile.ZipFile(dest)as z:
        assert z.testzip()is None
        for p in members:assert hashlib.sha256(z.read(str(p.relative_to(ROOT)))).hexdigest()==sha(p)
    seal(ROOT/'verified.json',dict(physical_episodes=len(records),physical_controls=sum(x['controls']for x in counts.values()),
        all_calls=sum(x['plans']for x in counts.values()),cohorts=counts,raw_manifest=sha(ROOT/'physical_manifest.json'),
        blinded_single_event=sha(ROOT/'heldout_fork_choice_lock.json'),bundle=sha(dest),reader=sha(ROOT/'reader/index.html'),
        whole_primary=sha(ROOT/'primary_native.json'),fresh_replication=sha(EXT/'report.json')))

if __name__=='__main__':finish()
